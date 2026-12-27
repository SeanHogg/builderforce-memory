/**
 * The knowledge index — a deterministic, LEANN-style index over knowledge-graph
 * cards (design: Builderforce.ai/docs/design/deterministic-knowledge-index.md).
 *
 * Exact → lexical → dense cascade; int8 codes with integer traversal; below
 * `exactBelow` cards an exact int8 scan, at or above it a high-degree-preserving
 * pruned graph stored as CSR; float vectors recomputed
 * only for the candidates being reranked. Every result is a pure function of
 * `(digest(), query, opts)`.
 *
 * Runs in a Worker, the browser and Node: no Node-only API anywhere.
 */

import type { EmbedderPort, GraphNeighbours, IndexDoc, IndexHit, IndexMode, IndexParams, IndexTier, KnowledgeIndex, KnowledgeIndexEntry, KnowledgeIndexJournal, SimilarPair } from './types.js';
import { availableTiers, canonicalKeys, createState, denseReady, graphNode, indexKeys, moveTerms, type DocEntry, type IndexState } from './state.js';
import { EmbeddingCache } from './embeddings.js';
import { runSteps, runStepsWithin, type CooperativeBudget, type Steps } from '../../knowledge/cooperative.js';
import { cascadeSearch, denseCandidates, type SearchContext, type SearchOptions } from './cascade.js';
import { compactState } from './compact.js';
import { expandHits } from './expand.js';
import { similarPairSteps, type SimilarPairsOptions } from './pairs.js';
import { digestSteps, hashDocText } from './digest.js';
import { deserializeState, deserializeSteps, serializeSteps } from './serialize.js';

/** A journaled card: the entry object and its keys at journal time. */
interface JournaledDoc { doc: DocEntry; keys: string[] }
/**
 * The compaction a journal was taken under. `compact()` replaces the snapshot object (and, under a new embedder, the
 * fingerprint, dims and scale) and clears every pending card's vector, so a card journaled before it can no longer be
 * put back exactly: a restore across a compaction is refused.
 */
interface CompactionEpoch { compacted: IndexState['compacted']; fingerprint: string; dims: number; scale: number }
const epochOf = (s: IndexState): CompactionEpoch => ({ compacted: s.compacted, fingerprint: s.fingerprint, dims: s.dims, scale: s.scale });
const sameEpoch = (a: CompactionEpoch, b: CompactionEpoch): boolean =>
    a.compacted === b.compacted && a.fingerprint === b.fingerprint && a.dims === b.dims && a.scale === b.scale;
/** What each journal records, kept off the opaque value a caller holds. */
const JOURNALS = new WeakMap<KnowledgeIndexJournal, {
    owner: DeterministicKnowledgeIndex;
    epoch: CompactionEpoch;
    prior: Map<string, JournaledDoc | undefined>;
}>();
const sameKeys = (a: readonly string[], b: readonly string[]): boolean => a.length === b.length && a.every((k, i) => k === b[i]);

/** `steps`, with `check` before each one that may follow a pause: together with what it reads, since a change can still land between a pause's end and the step. */
function* checkedSteps<T>(steps: Steps<T>, check: () => void): Steps<T> {
    let step = steps.next();
    while (!step.done) {
        yield;
        check();
        step = steps.next();
    }
    return step.value;
}

class DeterministicKnowledgeIndex implements KnowledgeIndex {
    private readonly _cache: EmbeddingCache | undefined;
    private _digest: string | null = null;
    /** Counts the changes, so a cooperative read of the whole state notices one that came in between its pauses. */
    private _changes = 0;

    constructor(
        private readonly _state: IndexState,
        private readonly _embedder: EmbedderPort | undefined,
    ) {
        this._cache = _embedder ? new EmbeddingCache(_embedder) : undefined;
    }

    private get _ctx(): SearchContext {
        return { state: this._state, embedder: this._embedder, cache: this._cache };
    }

    async upsert(docs: IndexDoc[]): Promise<void> {
        const s = this._state;
        const changed: DocEntry[] = [];
        for (const d of docs) {
            const entry: DocEntry = { id: d.id, text: d.text, keys: canonicalKeys(d.keys), hash: d.hash ?? hashDocText(d.text) };
            const prev = s.docs.get(d.id);
            if (prev) indexKeys(s, prev, false);
            if (prev && prev.hash === entry.hash) {
                prev.keys = entry.keys;
                indexKeys(s, prev, true);
                continue;
            }
            if (prev) s.pending.delete(prev);
            s.docs.set(entry.id, entry);
            indexKeys(s, entry, true);
            s.lexical.set(entry.id, entry.text);
            changed.push(entry);
        }
        this._changed();
        if (!denseReady(s, this._embedder) || !this._cache) return;
        // Only the cards that are live and not already coded in the graph need a vector.
        const toEmbed = changed.filter((e) => s.docs.get(e.id) === e && graphNode(s, e.id) < 0);
        const vecs = await this._cache.vectors(toEmbed);
        toEmbed.forEach((e, i) => {
            // A compaction during the wait may have coded the card: it waits for none then, and its vector would be stored.
            const node = s.compacted?.nodeOf.get(e.id);
            if (node === undefined || s.compacted!.hashes[node] !== e.hash) {
                e.vec = vecs[i];
                if (e.vec && s.docs.get(e.id) === e) s.pending.add(e);
            }
        });
        this._changes++;
    }

    remove(ids: string[]): void {
        const s = this._state;
        for (const id of ids) {
            const doc = s.docs.get(id);
            if (!doc) continue;
            indexKeys(s, doc, false);
            s.lexical.delete(id);
            s.pending.delete(doc);
            s.docs.delete(id);
        }
        this._changed();
    }

    search(q: string, opts?: SearchOptions): Promise<IndexHit[]> {
        return cascadeSearch(this._ctx, q, opts);
    }

    expand(hits: IndexHit[], graph: GraphNeighbours, opts?: { hops?: 1 | 2; edgeKinds?: string[] }): IndexHit[] {
        return expandHits(hits, graph, opts);
    }

    similarPairs(opts: SimilarPairsOptions): SimilarPair[] {
        return runSteps(similarPairSteps(this._state, opts));
    }

    similarPairsCooperative(opts: SimilarPairsOptions, budget: CooperativeBudget): Promise<SimilarPair[]> {
        return this._unchanged(similarPairSteps(this._state, opts), budget);
    }

    takeTermsFrom(other: DeterministicKnowledgeIndexType): void {
        if (other instanceof DeterministicKnowledgeIndex && other !== this) moveTerms(other._state, this._state);
    }

    compact(budget?: CooperativeBudget): Promise<void> {
        return compactState(this._state, this._embedder, this._cache, () => this._changed(), budget);
    }

    private _changed(): void {
        this._state.verifiedExact = undefined;
        this._digest = null;
        this._changes++;
    }

    digest(): string {
        return (this._digest ??= runSteps(digestSteps(this._state)));
    }

    async digestCooperative(budget: CooperativeBudget): Promise<string> {
        if (this._digest !== null) return this._digest;
        const at = this._changes;
        const digest = await this._unchanged(digestSteps(this._state), budget);
        // A write may have landed since the last step: this is then the digest from before it, not one to keep.
        if (this._changes === at) this._digest = digest;
        return digest;
    }

    tiers(): IndexTier[] {
        return availableTiers(this._state, this._embedder);
    }

    has(id: string): boolean {
        return this._state.docs.has(id);
    }

    ids(prefix = ''): string[] {
        const out: string[] = [];
        for (const id of this._state.docs.keys()) if (id.startsWith(prefix)) out.push(id);
        return out.sort();
    }

    journal(ids: Iterable<string>): KnowledgeIndexJournal {
        const prior = new Map<string, JournaledDoc | undefined>();
        for (const id of ids) {
            if (prior.has(id)) continue;
            const doc = this._state.docs.get(id);
            // The entry itself (its text and vector are never mutated in place), plus its keys: a same-hash upsert replaces them in place.
            prior.set(id, doc ? { doc, keys: [...doc.keys] } : undefined);
        }
        const journal: KnowledgeIndexJournal = Object.freeze({ ids: Object.freeze([...prior.keys()]) });
        JOURNALS.set(journal, { owner: this, epoch: epochOf(this._state), prior });
        return journal;
    }

    restore(journal: KnowledgeIndexJournal): void {
        const record = JOURNALS.get(journal);
        if (!record || record.owner !== this) throw new Error('knowledge-index: restore() was given a journal this index did not take');
        const s = this._state;
        // Checked before anything changes, so a refused restore leaves the index as it is.
        if (!sameEpoch(record.epoch, epochOf(s))) {
            throw new Error('knowledge-index: restore() refused — compact() ran after this journal was taken, so its cards can no longer be put back exactly');
        }
        for (const [id, was] of record.prior) {
            const now = s.docs.get(id);
            if (was && now === was.doc) {
                // The same card: only its keys can have changed.
                if (!sameKeys(now.keys, was.keys)) {
                    indexKeys(s, now, false);
                    now.keys = [...was.keys];
                    indexKeys(s, now, true);
                }
                continue;
            }
            if (now) {
                indexKeys(s, now, false);
                s.lexical.delete(id);
                s.pending.delete(now);
                s.docs.delete(id);
            }
            if (was) {
                was.doc.keys = [...was.keys];
                s.docs.set(id, was.doc);
                if (was.doc.vec) s.pending.add(was.doc);
                indexKeys(s, was.doc, true);
                s.lexical.set(id, was.doc.text);
            }
        }
        this._changed();
    }

    entry(id: string): KnowledgeIndexEntry | undefined {
        const doc = this._state.docs.get(id);
        // A copy of the keys: the caller cannot reach the live entry.
        return doc ? { hash: doc.hash, keys: [...doc.keys] } : undefined;
    }

    size(): number {
        return this._state.docs.size;
    }

    serialize(): Uint8Array {
        return runSteps(serializeSteps(this._state));
    }

    serializeCooperative(budget: CooperativeBudget): Promise<Uint8Array> {
        return this._unchanged(serializeSteps(this._state), budget);
    }

    /** `steps` over the whole state within `budget`; refuses the outcome when the state changed during a pause. */
    private _unchanged<T>(steps: Steps<T>, budget: CooperativeBudget): Promise<T> {
        const at = this._changes;
        return runStepsWithin(checkedSteps(steps, () => {
            if (this._changes !== at) throw new Error('knowledge-index: the index changed while it was being read; keep writes out until the read ends');
        }), budget);
    }

    /**
     * Diagnostics: the dense candidate ids for `q` before the float rerank (the
     * integer graph walk plus not-yet-compacted cards). Empty without the dense tier.
     */
    async denseCandidates(q: string, n: number): Promise<string[]> {
        if (!denseReady(this._state, this._embedder) || !this._cache) return [];
        return denseCandidates(this._ctx, await this._cache.query(q), n);
    }

    /** Diagnostics: stored bytes of the int8 codes and the CSR graph, against float32. */
    storage(): KnowledgeIndexStorage {
        const c = this._state.compacted;
        if (!c) return { mode: null, nodes: 0, codeBytes: 0, graphBytes: 0, float32Bytes: 0 };
        let codeBytes = 0;
        for (const code of c.codes) codeBytes += code?.byteLength ?? 0;
        let graphBytes = 0;
        for (const l of c.graph.layers) graphBytes += (l.nodes?.byteLength ?? 0) + l.offsets.byteLength + l.neighbours.byteLength;
        return { mode: c.mode, nodes: c.ids.length, codeBytes, graphBytes, float32Bytes: c.ids.length * this._state.dims * 4 };
    }
}

export interface KnowledgeIndexStorage {
    /** How the dense tier searches the codes; null before the first compaction with an embedder. */
    mode: IndexMode | null;
    nodes: number;
    codeBytes: number;
    graphBytes: number;
    /** What the same nodes would take as float32 vectors. */
    float32Bytes: number;
}

/** The concrete index type: the contract plus diagnostics. */
export type DeterministicKnowledgeIndexType = KnowledgeIndex & {
    /** The shipped index always lists its ids (the contract's `ids` is optional for hosts' own indexes). */
    ids(prefix?: string): string[];
    /** The shipped index always answers `entry` (optional in the contract for the same reason as `ids`). */
    entry(id: string): KnowledgeIndexEntry | undefined;
    /** The shipped index always journals and restores (optional in the contract for the same reason as `ids`). */
    journal(ids: Iterable<string>): KnowledgeIndexJournal;
    restore(journal: KnowledgeIndexJournal): void;
    denseCandidates(q: string, n: number): Promise<string[]>;
    storage(): KnowledgeIndexStorage;
    /** `digest()`, pausing by `budget`. Rejects when the index changes meanwhile. */
    digestCooperative(budget: CooperativeBudget): Promise<string>;
    /** `serialize()`, pausing by `budget`: the same bytes. Rejects when the index changes meanwhile. */
    serializeCooperative(budget: CooperativeBudget): Promise<Uint8Array>;
    /** `similarPairs()`, pausing by `budget`: the same pairs. Rejects when the index changes meanwhile. */
    similarPairsCooperative(opts: SimilarPairsOptions, budget: CooperativeBudget): Promise<SimilarPair[]>;
    /**
     * Moves the lexical terms `other` has built to this index, which is about to replace it: its next search does not build
     * them again, and only one set is ever held. Any difference between their cards is allowed for. A search running on either
     * keeps the terms it began with: one on `other` goes on over the cards of this index, less those `other` does not hold.
     * `other` stays correct, but builds its terms again if it is searched after this.
     */
    takeTermsFrom(other: DeterministicKnowledgeIndexType): void;
};

export function createKnowledgeIndex(
    opts: { embedder?: EmbedderPort; params?: Partial<IndexParams> } = {},
): DeterministicKnowledgeIndexType {
    return new DeterministicKnowledgeIndex(createState(opts.params, opts.embedder), opts.embedder);
}

/**
 * Loads a serialized index. With no embedder, or one of another fingerprint, the
 * dense tier is absent until `compact()` re-embeds every card under the new one.
 */
export function loadKnowledgeIndex(bytes: Uint8Array, embedder?: EmbedderPort): DeterministicKnowledgeIndexType {
    return new DeterministicKnowledgeIndex(deserializeState(bytes), embedder);
}

/** {@link loadKnowledgeIndex}, pausing by `budget`: a large index does not hold the host's thread while it loads. */
export async function loadKnowledgeIndexCooperative(bytes: Uint8Array, embedder: EmbedderPort | undefined, budget: CooperativeBudget): Promise<DeterministicKnowledgeIndexType> {
    return new DeterministicKnowledgeIndex(await runStepsWithin(deserializeSteps(bytes), budget), embedder);
}

export type { DenseRanking, EmbedderPort, GraphNeighbours, IndexDoc, IndexHit, IndexMode, IndexParams, IndexTier, KnowledgeIndex, KnowledgeIndexEntry, KnowledgeIndexJournal, SimilarPair } from './types.js';
/** The keys an index stores for a card's `keys` (folded, empties dropped, unique, sorted): what `KnowledgeIndex.entry` returns, for a host to compare against. */
export { canonicalKeys as canonicalIndexKeys } from './state.js';
export { knowledgeIndexHeader } from './serialize.js';
export { EXACT_PAIR_BUDGET } from './scan.js';
export { DEFAULT_INDEX_PARAMS } from './state.js';
export { codeTokenize } from './tokenize.js';
export { chunkRecordBody, chunkRecordDoc, chunkRecordDocs, chunkRecordId, parseChunkRecordId } from './chunkRecord.js';
export type { ChunkRecord, ChunkRecordRef } from './chunkRecord.js';
export { hashDocText } from './digest.js';
export {
    EMBEDDING_FINGERPRINT_TAG, fingerprintStatus, formatEmbeddingFingerprint, isFingerprintCurrent, parseEmbeddingFingerprint,
} from './fingerprint.js';
export type { EmbeddingFingerprint, EmbeddingPooling, FingerprintStatus } from './fingerprint.js';
export {
    EMBEDDER_CHAIN, HOSTED_EMBEDDER_PROVIDERS, QWEN3_EMBEDDING, declaredEmbedderFingerprint, embedderChainFor, embedderForHost, hostedEmbedderLink, hostedEmbedderModel,
} from './embedderChain.js';
export { acceptedRevisions, checkRecipe, engineEmbeddingRevision, type EmbedRecipe } from './embeddingRecipe.js';
export type { EmbedderDeclaration, EmbedderSurface, HostedEmbedderProvider } from './embedderChain.js';
export { sha256, sha256Hex, Sha256 } from './sha256.js';
export { EXPAND_HOP_DECAY } from './expand.js';
