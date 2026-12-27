/**
 * cascade.ts — the knowledge index's search: cheapest tier first.
 *
 *   1. exact    — the folded `keys` map; a hit scores 1.0, and when the exact hits
 *                 fill `k` nothing else runs;
 *   2. lexical  — BM25 over card text with the code-aware tokenizer;
 *   3. dense    — int8 search for `k × rerankFactor` candidates (an exact scan
 *                 below `exactBelow` cards, the HNSW graph walk at or above it;
 *                 plus the cards not yet compacted), then a float rerank over vectors
 *                 recomputed through the hash-keyed LRU;
 *   4. fuse     — RRF over the lexical and dense lists, by the embedder's own ranking
 *                 values when it has any; exact hits stay on top at 1.0; fused hits follow in {@link compareHits} order.
 *
 * Dense runs only with an embedder of the stored fingerprint — otherwise the tier
 * is absent, never silently replaced.
 *
 * A search waits (for its budget, for the embedder), and a write or a compaction may land meanwhile. So what belongs to one
 * snapshot (its nodes, codes and scale, the lexical terms, a card's vector) is taken once and kept across the waits, and a
 * card removed meanwhile is dropped at the end.
 */

import { reciprocalRankFusion } from '../fusion.js';
import { compareDenseHits, compareHits } from '../order.js';
import type { CooperativeBudget } from '../../knowledge/cooperative.js';
import { cosineSimilarity } from '../../similarity/index.js';
import type { EmbedderPort, IndexHit, IndexTier } from './types.js';
import { denseReady, graphNode, isLiveNode, type Compacted, type DocEntry, type IndexState } from './state.js';
import type { EmbeddingCache } from './embeddings.js';
import { dotInt8, quantize } from './quantize.js';
import { searchGraph } from './traverse.js';
import { scanCodes } from './scan.js';
import { foldKey } from './tokenize.js';

export interface SearchContext {
    state: IndexState;
    embedder?: EmbedderPort;
    /** The embedder's recompute cache; present whenever `embedder` is. */
    cache?: EmbeddingCache;
}

export interface SearchOptions {
    k?: number;
    tiers?: IndexTier[];
    /** Pauses the search's long loops (the exact scan, a first search's term building) when it is due. The result is the same. */
    budget?: CooperativeBudget;
}

/** Exact-tier ids for `q`, ascending. */
function exactIds(state: IndexState, q: string): string[] {
    const ids = state.keys.get(foldKey(q));
    return ids ? [...ids].sort() : [];
}

/** Graph mode: the HNSW walk over the codes (lean mode recomputes dropped codes), best `n` live ids. */
async function graphCandidates(ctx: SearchContext, c: Compacted, scale: number, qc: Int8Array, n: number): Promise<string[]> {
    const { state, cache } = ctx;
    const recomputed = new Map<number, Int8Array>();
    const codeOf = (node: number) => c.codes[node] ?? recomputed.get(node);
    const found = await searchGraph(c.graph, {
        score: (node) => {
            const code = codeOf(node);
            return code ? dotInt8(qc, code) : -Infinity;
        },
        ensure: cache && state.params.lean ? (nodes) => {
            const live = nodes.filter((node) => !codeOf(node) && isLiveNode(state, c, node));
            if (live.length === 0) return undefined;
            return cache.vectors(live.map((node) => state.docs.get(c.ids[node]!)!)).then((vecs) => {
                live.forEach((node, i) => recomputed.set(node, quantize(vecs[i]!, scale)));
            });
        } : undefined,
    }, Math.max(state.params.efSearch, n));
    const out: string[] = [];
    for (const hit of found) {
        if (out.length >= n) break;
        if (hit.score !== -Infinity && isLiveNode(state, c, hit.node)) out.push(c.ids[hit.node]!);
    }
    return out;
}

/**
 * Dense candidates before the float rerank: the best `n` live coded nodes by
 * integer dot product (an exact scan in exact mode, the graph walk in graph mode),
 * plus the best `n` cards not yet compacted. Ids, unordered between the two
 * sources (the rerank orders them).
 */
export async function denseCandidates(ctx: SearchContext, qv: Float32Array, n: number, budget?: CooperativeBudget): Promise<string[]> {
    const { state } = ctx;
    const out = new Set<string>();
    const { compacted: c, scale } = state;
    // Looked for before the walk and after it: a compaction during it codes the cards waiting now (and drops their vectors),
    // a write during it brings others.
    const waiting = new Map<DocEntry, number>();
    const addWaiting = (): void => {
        for (const doc of state.pending) {
            if (doc.vec && !waiting.has(doc) && graphNode(state, doc.id) < 0) waiting.set(doc, cosineSimilarity(qv, doc.vec));
        }
    };
    addWaiting();
    if (c && scale > 0) {
        const qc = quantize(qv, scale);
        const ids = c.mode === 'exact'
            // A card removed while the scan paused is no candidate any more.
            ? (await scanCodes(state, c, qc, n, budget)).map((hit) => c.ids[hit.node]!).filter((id) => state.docs.has(id))
            : await graphCandidates(ctx, c, scale, qc, n);
        for (const id of ids) out.add(id);
        if (!waiting.size && !state.pending.size) return [...out];
    }
    addWaiting();
    const pending = [...waiting].filter(([doc]) => state.docs.get(doc.id) === doc).map(([{ id }, score]) => ({ id, score }));
    for (const hit of pending.sort(compareDenseHits).slice(0, n)) out.add(hit.id);
    return [...out];
}

/** The dense tier: candidates, then float recompute + rerank, best first. */
async function denseRank(ctx: SearchContext, q: string, n: number, budget?: CooperativeBudget): Promise<Array<{ id: string; score: number }>> {
    const cache = ctx.cache!;
    const qv = await cache.query(q);
    const ids = await denseCandidates(ctx, qv, n, budget);
    const docs = ids.map((id) => ctx.state.docs.get(id)).filter((d) => d !== undefined);
    // Read before the wait: a compaction during it drops the vectors of the cards it codes.
    const vecs = docs.map((d) => d.vec);
    const fresh = await cache.vectors(docs.filter((_, i) => !vecs[i]));
    let next = 0;
    return docs
        .map((d, i) => ({ id: d.id, score: cosineSimilarity(qv, vecs[i] ?? fresh[next++]!) }))
        .sort(compareDenseHits)
        .slice(0, n);
}

/** Runs the cascade. A pure function of the state (its digest), `q` and `opts`, unless the index is written while it waits. */
export async function cascadeSearch(ctx: SearchContext, q: string, opts: SearchOptions = {}): Promise<IndexHit[]> {
    const { state } = ctx;
    const k = Math.max(0, opts.k ?? 10);
    if (k === 0 || state.docs.size === 0) return [];
    // Exact and lexical are always available. A complete key match needs no embedder check.
    const exact: IndexHit[] = !opts.tiers || opts.tiers.includes('exact')
        ? exactIds(state, q).map((id) => ({ id, score: 1, tier: 'exact' as const }))
        : [];
    if (exact.length >= k) return exact.length === k ? exact : exact.slice(0, k);
    const useLexical = !opts.tiers || opts.tiers.includes('lexical');
    const useDense = (!opts.tiers || opts.tiers.includes('dense')) && denseReady(state, ctx.embedder);
    const exactSet = new Set(exact.map((h) => h.id));

    const n = Math.max(k, k * state.params.rerankFactor);
    // `takeTermsFrom` may move the state's terms while this builds them: the search goes on with the ones it began.
    const terms = state.lexical;
    if (opts.budget && useLexical) await terms.build(opts.budget);
    const lexical = useLexical
        ? terms.search(q, n + exact.length).filter((h) => !exactSet.has(h.id)).map((h) => h.id)
        : [];
    const dense = useDense
        ? (await denseRank(ctx, q, n + exact.length, opts.budget)).filter((h) => !exactSet.has(h.id)).map((h) => h.id)
        : [];

    const lexicalSet = new Set(lexical);
    const ranking = useDense ? ctx.embedder?.ranking : undefined;
    const lists = [{ ids: lexical }, { ids: dense, weight: ranking?.vectorWeight }].filter((l) => l.ids.length > 0);
    const fused = reciprocalRankFusion(lists, ranking?.rrfK ?? state.params.rrfK)
        .map((h): IndexHit => ({ id: h.id, score: h.score, tier: lexicalSet.has(h.id) ? 'lexical' : 'dense' }));
    return [...exact, ...fused.sort(compareHits)].filter((h) => state.docs.has(h.id)).slice(0, k);
}
