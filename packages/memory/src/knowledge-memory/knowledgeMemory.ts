/**
 * knowledge-memory/knowledgeMemory.ts — the persistent knowledge/retrieval layer.
 *
 * Lifecycle: capture → normalise → chunk → metadata → embed (injected embedder) → index
 * (BM25 + dense) → retrieve (the package's hybrid pipeline: RRF + filters + recency + rerank
 * hook) → assemble context (dedup, compress, token budget, citations) → update/delete →
 * compact (retention). Incremental: a document whose normalised content hash is unchanged is
 * never re-embedded; a changed document re-embeds only chunks whose hash is new. Vectors are
 * stamped with the embedder fingerprint; on restore a document made under another
 * fingerprint is reported stale, never compared.
 *
 * Engine-free and browser-safe: no `node:*` and no memory-engine import.
 */

import { hashText, hashText64 } from '../ingest/hash.js';
import type { DenseIndexOptions } from '../retrieval/dense/denseIndex.js';
import type { VectorIndexKind } from '../retrieval/dense/vectorIndex.js';
import { assembleContext as assemblePassages } from '../rag/assembleContext.js';
import { toUnit } from '../retrieval/dense/vectorMath.js';
import { isFingerprintCurrent } from '../retrieval/knowledge-index/fingerprint.js';
import { estimateTokens } from '../tokens/index.js';
import { KnowledgeCatalog } from './catalog.js';
import { embedderSpaceOf } from './embedderSpace.js';
import { createMutationQueue } from './mutationQueue.js';
import { retrieveKnowledge } from './retrieve.js';
import { chunkText, normalizeText, type ChunkOptions } from './text.js';
import type {
    AssembledContext,
    ContextOptions,
    IngestResult,
    KnowledgeDocument,
    KnowledgeHit,
    KnowledgePersistence,
    RetentionPolicy,
    RetrieveOptions,
    StoredChunk,
    StoredKnowledgeDoc,
    TextEmbedder,
} from './types.js';

export interface KnowledgeMemoryOptions extends DenseIndexOptions {
    embedder: TextEmbedder;
    persistence?: KnowledgePersistence;
    chunk?: ChunkOptions;
    /** Clock (epoch ms). Default `Date.now`. */
    now?: () => number;
}

export interface KnowledgeMemoryStats {
    documents: number;
    chunks: number;
    totalChunkTokens: number;
}

export interface KnowledgeMemory {
    /** Restore the persisted index. Returns ids of documents made under another embedder fingerprint (need re-ingest). */
    load(): Promise<{ restored: number; stale: string[] }>;
    ingest(doc: KnowledgeDocument): Promise<IngestResult>;
    ingestMany(docs: KnowledgeDocument[]): Promise<IngestResult[]>;
    remove(id: string): Promise<boolean>;
    get(id: string): StoredKnowledgeDoc | undefined;
    retrieve(query: string, opts?: RetrieveOptions): Promise<KnowledgeHit[]>;
    assembleContext(query: string, opts: ContextOptions): Promise<AssembledContext>;
    /** Retention/maintenance; returns removed ids. */
    compact(policy: RetentionPolicy): Promise<string[]>;
    stats(): KnowledgeMemoryStats;
    /** Which dense index is serving queries now (`'auto'` reports what it has switched to). */
    indexKind(): VectorIndexKind;
}

export function createKnowledgeMemory(options: KnowledgeMemoryOptions): KnowledgeMemory {
    const { embedder, persistence } = options;
    const space = embedderSpaceOf(embedder);
    const { fingerprint } = space;
    const clock = options.now ?? Date.now;
    const catalog = new KnowledgeCatalog(space.dimensions, options);
    const serialize = createMutationQueue();
    const env = { catalog, embedder, space, clock };

    const ingest = (input: KnowledgeDocument): Promise<IngestResult> => serialize(input.id, () => ingestNow(input));

    async function ingestNow(input: KnowledgeDocument): Promise<IngestResult> {
        const text = normalizeText(input.text);
        const hash = hashText64(text);
        const prior = catalog.doc(input.id);
        const kind = input.kind ?? 'business-doc';
        const metaSame =
            prior !== undefined &&
            prior.kind === kind &&
            prior.title === input.title &&
            prior.uri === input.uri &&
            JSON.stringify(prior.metadata) === JSON.stringify(input.metadata ?? {});
        if (prior && prior.contentHash === hash && isFingerprintCurrent(prior.fingerprint, fingerprint) && metaSame) {
            return { id: input.id, status: 'unchanged', version: prior.version, chunks: prior.chunks.length, embedded: 0 };
        }

        // Reuse vectors of chunks whose text is unchanged (same fingerprint only). Keyed by the
        // chunk TEXT, not its 32-bit hash: a hash collision must never reuse another chunk's vector
        // or drop a distinct chunk as a "duplicate".
        const reusable = new Map<string, Float32Array>();
        if (prior && isFingerprintCurrent(prior.fingerprint, fingerprint)) for (const c of prior.chunks) reusable.set(c.text, c.vector);

        const seen = new Set<string>();
        const stored: StoredChunk[] = [];
        let embedded = 0;
        for (const piece of chunkText(text, options.chunk)) {
            if (seen.has(piece.text)) continue; // duplicate chunk within the source
            seen.add(piece.text);
            const h = hashText(piece.text);
            let vector = reusable.get(piece.text);
            if (!vector) {
                const candidate = await embedder.embed(piece.text);
                if (!space.inSpace() || !space.validVector(candidate)) {
                    throw new Error('Knowledge embedder returned a vector outside the store embedding space');
                }
                vector = toUnit(candidate);
                embedded++;
            }
            stored.push({
                id: `${input.id}#${stored.length}`,
                index: stored.length,
                start: piece.start,
                text: piece.text,
                hash: h,
                tokens: estimateTokens(piece.text),
                vector,
            });
        }

        const doc: StoredKnowledgeDoc = {
            id: input.id,
            kind,
            ...(input.title !== undefined ? { title: input.title } : {}),
            ...(input.uri !== undefined ? { uri: input.uri } : {}),
            metadata: { ...(input.metadata ?? {}) },
            updatedAt: input.updatedAt ?? clock(),
            version: prior && prior.contentHash === hash ? prior.version : (prior?.version ?? 0) + 1,
            contentHash: hash,
            fingerprint,
            chunks: stored,
        };
        catalog.unindex(input.id);
        catalog.index(doc);
        await persistence?.put(doc);
        return { id: doc.id, status: prior ? 'updated' : 'added', version: doc.version, chunks: stored.length, embedded };
    }

    const remove = (id: string): Promise<boolean> =>
        serialize(id, async () => {
            const had = catalog.doc(id) !== undefined;
            catalog.unindex(id);
            await persistence?.delete(id);
            return had;
        });

    const retrieve = (query: string, opts: RetrieveOptions = {}): Promise<KnowledgeHit[]> => retrieveKnowledge(env, query, opts);

    async function assembleContext(query: string, opts: ContextOptions): Promise<AssembledContext> {
        const hits = await retrieve(query, { ...opts, topK: opts.topK ?? 8 });
        const assembled = assemblePassages(hits, {
            tokenBudget: opts.tokenBudget,
            textOf: (hit) => hit.text,
            headerOf: ({ source: s }) => `${s.sourceId} v${s.version} §${s.chunkIndex}`,
        });
        return {
            text: assembled.text,
            tokens: assembled.tokens,
            citations: assembled.kept.map((k) => k.source),
            hits: assembled.kept,
            duplicatesRemoved: assembled.duplicatesRemoved,
            droppedForBudget: assembled.droppedForBudget,
        };
    }

    /** Ids a retention policy removes: over-age first, then the oldest beyond `maxDocuments`. */
    function expired(policy: RetentionPolicy): string[] {
        const now = policy.now ?? clock();
        const keep = new Set(policy.keepKinds ?? ['approved']);
        const removed: string[] = [];
        const candidates: StoredKnowledgeDoc[] = [];
        for (const d of catalog.docs()) {
            if (keep.has(d.kind)) continue;
            if (policy.maxAgeMs !== undefined && now - d.updatedAt > policy.maxAgeMs) removed.push(d.id);
            else if (policy.maxDocuments !== undefined) candidates.push(d);
        }
        if (policy.maxDocuments !== undefined) {
            const over = catalog.documentCount - removed.length - policy.maxDocuments;
            if (over > 0) {
                candidates.sort((a, b) => a.updatedAt - b.updatedAt || (a.id < b.id ? -1 : 1));
                const count = Math.min(candidates.length, Math.floor(over));
                for (let i = 0; i < count; i++) removed.push(candidates[i]!.id);
            }
        }
        return removed;
    }

    return {
        async load() {
            const stale: string[] = [];
            let restored = 0;
            for (const d of persistence ? await persistence.load() : []) {
                if (!isFingerprintCurrent(d.fingerprint, fingerprint) || d.chunks.some((chunk) => !space.validVector(chunk.vector))) {
                    stale.push(d.id);
                    continue;
                }
                catalog.unindex(d.id);
                catalog.index({ ...d, chunks: d.chunks.map((c) => ({ ...c, vector: Float32Array.from(c.vector) })) });
                restored++;
            }
            return { restored, stale };
        },
        ingest,
        async ingestMany(list) {
            const out: IngestResult[] = [];
            for (const d of list) out.push(await ingest(d));
            return out;
        },
        remove,
        get: (id) => catalog.doc(id),
        indexKind: () => catalog.dense.kind,
        retrieve,
        assembleContext,
        async compact(policy) {
            const removed = expired(policy);
            for (const id of removed) await remove(id);
            return removed;
        },
        stats: () => ({ documents: catalog.documentCount, chunks: catalog.chunkCount, totalChunkTokens: catalog.totalChunkTokens() }),
    };
}
