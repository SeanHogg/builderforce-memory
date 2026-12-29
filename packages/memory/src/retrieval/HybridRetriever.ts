/**
 * HybridRetriever — dense + sparse retrieval with rank fusion and diversity rerank.
 *
 * This is the piece that takes the memory layer from "cosine-only similarity" to a
 * full hybrid RAG retriever:
 *
 *   1. Dense:  cosine over embeddings (SSM hidden-state vectors, or any embedder).
 *   2. Sparse: BM25 lexical scoring (catches exact tokens dense search misses).
 *      Entities: an optional third arm links facts by shared names (off by default).
 *   3. Fuse:   Reciprocal Rank Fusion (or score fusion) combines the rankings.
 *   4. Signals: optional importance weighting, half-life recency decay and a boost for
 *      the period the query asks about, over the fused scores (off by default).
 *   5. Rerank: optional MMR pass for relevance/novelty trade-off (diversity), and
 *      an optional rerank hook ({@link hybridRetrieveAsync}).
 *
 * Steps 3–5 live in `hybridRank.ts` and run over any pair of ranked arms, so a store with
 * persistent indexes shares them; this file computes the arms by brute force over a candidate
 * list. It is storage-agnostic — give it candidates (id + text + optional vector) and a query
 * (text + optional vector). It degrades gracefully: no query vector / no candidate vectors →
 * BM25-only; no overlap → dense-only.
 */

import { bm25Search } from './bm25.js';
import { entityArm } from './entityArm.js';
import { denseSearch, type SearchHit } from './hnsw.js';
import { rankArms, rankArmsReranked, type HybridArms, type HybridRerankOptions } from './hybridRank.js';
import type { HybridHit, HybridQuery, HybridRetrieveOptions, RetrievalCandidate } from './hybridTypes.js';
import { contentTokens } from './recallTerms.js';
import { parseTimeWindow } from './timeWindow.js';

export type { HybridHit, HybridQuery, HybridRetrieveOptions, RetrievalCandidate } from './hybridTypes.js';

/** `opts` with the period the query asks about resolved, when `timeAware` asks for it. */
function withTimeWindow<T extends HybridRetrieveOptions>(query: HybridQuery, opts: T): T {
    if (!opts.timeAware || opts.timeWindow) return opts;
    const timeWindow = parseTimeWindow(query.text, opts.now ?? Date.now());
    return timeWindow ? { ...opts, timeWindow } : opts;
}

/** The rankings of `candidates` (after `opts.filter`), best first, capped at `opts.candidatePool`. */
function rankedArms(
    query: HybridQuery,
    candidates: RetrievalCandidate[],
    opts: HybridRetrieveOptions,
): { arms: HybridArms; byId: Map<string, RetrievalCandidate> } {
    const eligible = opts.filter ? candidates.filter(opts.filter) : candidates;
    const byId = new Map(eligible.map((c) => [c.id, c]));

    // Dense ranking (cosine, ANN-accelerated above the threshold).
    let dense: SearchHit[] = [];
    if (query.vector) {
        const vectored = eligible
            .filter((c): c is RetrievalCandidate & { vector: Float32Array } => !!c.vector && c.vector.length > 0)
            .map((c) => ({ id: c.id, vector: c.vector }));
        // Rank the full vectored set (k = all) so fusion sees the complete dense ordering;
        // denseSearch uses an exact scan under the threshold and HNSW above it, so behaviour
        // is identical for small stores.
        dense = denseSearch(query.vector, vectored, vectored.length, opts.annThreshold ?? 256);
    }

    // Sparse ranking (BM25).
    const sparse = bm25Search(query.text, eligible, opts.contentTerms ? { tokenize: contentTokens, ...opts.bm25 } : opts.bm25);
    const entityWeight = opts.entityWeight ?? 0;
    const extra = entityWeight > 0 ? [{ hits: entityArm(query.text, eligible), weight: entityWeight }] : [];
    return { arms: { dense, sparse, extra }, byId };
}

/**
 * Runs the full hybrid pipeline over `candidates` and returns the top-K hits.
 * Pure given its inputs (embeddings are supplied by the caller) so it is directly
 * unit-testable without a model or vector DB.
 */
export function hybridRetrieve(
    query: HybridQuery,
    candidates: RetrievalCandidate[],
    opts: HybridRetrieveOptions = {},
): HybridHit[] {
    if (candidates.length === 0) return [];
    const { arms, byId } = rankedArms(query, candidates, opts);
    return rankArms(arms, (id) => byId.get(id)!, query.vector, withTimeWindow(query, opts));
}

/**
 * {@link hybridRetrieve} with a rerank hook: the hook sees the best `topK × 4` fused hits
 * (projected through `project`, default the hit itself) and its result is cut to `topK`.
 */
export async function hybridRetrieveAsync<T = HybridHit>(
    query: HybridQuery,
    candidates: RetrievalCandidate[],
    opts: HybridRetrieveOptions & HybridRerankOptions<T> = {},
): Promise<T[]> {
    if (candidates.length === 0) return [];
    const { arms, byId } = rankedArms(query, candidates, opts);
    return rankArmsReranked(arms, (id) => byId.get(id)!, query, withTimeWindow(query, opts));
}
