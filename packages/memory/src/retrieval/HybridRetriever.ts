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
 *      Before fusion, facts can lend part of their score to the ones written next to them.
 *   4. Signals: optional importance weighting, half-life recency decay and boosts for the
 *      period and the speaker the query names, over the fused scores (off by default).
 *   5. Rerank: optional MMR pass for relevance/novelty trade-off (diversity), and
 *      an optional rerank hook ({@link hybridRetrieveAsync}).
 *
 * Steps 3–5 live in `hybridRank.ts` and run over any pair of ranked arms, so a store with
 * persistent indexes shares them; this file computes the arms by brute force over a candidate
 * list. It is storage-agnostic — give it candidates (id + text + optional vector) and a query
 * (text + optional vector). It degrades gracefully: no query vector / no candidate vectors →
 * BM25-only; no overlap → dense-only.
 */

import { bm25Search, type Bm25Tokenizer } from './bm25.js';
import { adjacentFacts, queryWords, withNeighbours } from './contextSignals.js';
import { entityArm } from './entityArm.js';
import { denseSearch } from './hnsw.js';
import { rankArms, rankArmsReranked, type HybridArms, type HybridRerankOptions } from './hybridRank.js';
import type { HybridHit, HybridQuery, HybridRetrieveOptions, RankedArm, RetrievalCandidate } from './hybridTypes.js';
import { contentTokens, stemmedTokens } from './recallTerms.js';
import { parseTimeWindow } from './timeWindow.js';

export type { HybridHit, HybridQuery, HybridRetrieveOptions, RetrievalCandidate } from './hybridTypes.js';

/** `opts` with what the query itself says filled in: the period it asks about and the people it names. */
function resolveSignals<T extends HybridRetrieveOptions>(query: HybridQuery, opts: T): T {
    const timeWindow = opts.timeWindow
        ?? (opts.timeAware ? parseTimeWindow(query.text, opts.now ?? Date.now()) : undefined);
    const speakers = opts.speakers ?? ((opts.speakerBoost ?? 1) !== 1 ? queryWords(query.text) : undefined);
    return { ...opts, ...(timeWindow && { timeWindow }), ...(speakers && { speakers }) };
}

/** The keyword tokenizer the options ask for; `undefined` = BM25's own. */
export function recallTokenizer(opts: HybridRetrieveOptions): Bm25Tokenizer | undefined {
    if (opts.stemTerms) return stemmedTokens;
    return opts.contentTerms ? contentTokens : undefined;
}

/** The rankings of `candidates` (after `opts.filter`), best first, capped at `opts.candidatePool`. */
function rankedArms(
    query: HybridQuery,
    candidates: RetrievalCandidate[],
    opts: HybridRetrieveOptions,
): { arms: HybridArms; byId: Map<string, RetrievalCandidate> } {
    const eligible = opts.filter ? candidates.filter(opts.filter) : candidates;
    const byId = new Map(eligible.map((c) => [c.id, c]));

    // Dense ranking (cosine).
    let dense: RankedArm[] = [];
    if (query.vector) {
        const vectored = eligible
            .filter((c): c is RetrievalCandidate & { vector: Float32Array } => !!c.vector && c.vector.length > 0)
            .map((c) => ({ id: c.id, vector: c.vector }));
        // Rank the full vectored set (k = all) so fusion sees the complete dense ordering. An
        // index built for this one call cannot pay off, so the scan is exact unless asked otherwise.
        dense = denseSearch(query.vector, vectored, vectored.length, opts.annThreshold ?? Infinity);
    }

    // Sparse ranking (BM25).
    const tokenize = recallTokenizer(opts);
    let sparse: RankedArm[] = bm25Search(query.text, eligible, tokenize ? { tokenize, ...opts.bm25 } : opts.bm25);

    // Neighbours come from `eligible`, so a filtered-out fact never lends its score.
    const contextWeight = opts.contextWeight ?? 0;
    if (contextWeight > 0) {
        const adjacent = adjacentFacts(eligible);
        dense = withNeighbours(dense, adjacent, contextWeight);
        sparse = withNeighbours(sparse, adjacent, contextWeight);
    }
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
    return rankArms(arms, (id) => byId.get(id)!, query.vector, resolveSignals(query, opts));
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
    return rankArmsReranked(arms, (id) => byId.get(id)!, query, resolveSignals(query, opts));
}
