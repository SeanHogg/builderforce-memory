/**
 * hybridTypes.ts — the shapes of the hybrid retrieval pipeline (`HybridRetriever.ts` ranks a
 * candidate list; `hybridRank.ts` fuses already-ranked arms from a persistent index).
 */

import type { Bm25Options } from './bm25.js';
import type { TimeWindow } from './timeWindow.js';

export interface RetrievalCandidate {
    id: string;
    text: string;
    /** Precomputed embedding. Omit to exclude this candidate from the dense pass. */
    vector?: Float32Array;
    /** Importance 0–1, read only when {@link HybridRetrieveOptions.importanceWeight} is on. Default 0.5. */
    importance?: number;
    /** Unix-ms write time, read only when {@link HybridRetrieveOptions.recencyHalfLifeDays} is set. */
    timestamp?: number;
    /** Precomputed `extractEntities(text)`, read only when {@link HybridRetrieveOptions.entityWeight} is on. */
    entities?: readonly string[];
}

export interface HybridQuery {
    text: string;
    /** Query embedding. Omit for BM25-only retrieval. */
    vector?: Float32Array;
}

export interface HybridRetrieveOptions {
    /** Number of results to return. Default 5. */
    topK?: number;
    /** Score fusion for durable facts, or rank fusion for document retrieval. Default 'rrf'. */
    fusion?: 'weighted' | 'rrf';
    /** RRF damping constant. Default 60. */
    rrfK?: number;
    /** Relative weight of the dense ranking in fusion. Default 1. */
    denseWeight?: number;
    /** Relative weight of the sparse (BM25) ranking in fusion. Default 1. */
    sparseWeight?: number;
    /** Apply MMR diversity rerank over the fused top results. Default true. */
    rerank?: boolean;
    /** MMR relevance/diversity trade-off (1 = pure relevance). Default 0.7. */
    mmrLambda?: number;
    /** BM25 tuning. */
    bm25?: Bm25Options;
    /**
     * Score BM25 over content terms (`contentTokens`): function words dropped, plurals
     * folded. `bm25.tokenize` wins when both are set. Default false: every word counts.
     */
    contentTerms?: boolean;
    /**
     * Candidate count at/above which the dense pass uses an HNSW ANN index
     * instead of an exact cosine scan (O(log N) vs O(N)). Default 256.
     */
    annThreshold?: number;
    /**
     * Multiply each fused score by `0.5 + importance` (candidate importance,
     * default 0.5 ⇒ ×1) — the same factor the cloud recall applies. Default false.
     */
    importanceWeight?: boolean;
    /**
     * Half-life, in days, of the recency decay applied to each fused score from
     * the candidate's `timestamp` (see `decay.ts`). 0/unset = no decay. A
     * candidate with no timestamp is not decayed.
     */
    recencyHalfLifeDays?: number;
    /** Clock for the recency decay and for relative times in the query (Unix ms). Default `Date.now()`. */
    now?: number;
    /**
     * Weight of the entity arm (see `entityArm.ts`): facts sharing a name with the query,
     * and facts one shared name away from those. Default 0 (off).
     */
    entityWeight?: number;
    /** Read the period the query asks about ("last week", "in March 2024") into `timeWindow`. English only. Default false. */
    timeAware?: boolean;
    /**
     * Favour candidates whose `timestamp` falls in this period, and skip the recency decay,
     * which would otherwise punish the older facts asked for. A boost, not a filter: a write
     * time is not always the event time. Set it directly, or let `timeAware` resolve it.
     */
    timeWindow?: TimeWindow;
    /**
     * Candidate predicate applied in BOTH arms (a metadata / chunk filter): a candidate that
     * fails it is never ranked by the dense or the sparse pass. Default: every candidate passes.
     */
    filter?: (candidate: RetrievalCandidate) => boolean;
    /** Hits taken from each of the dense and sparse rankings before fusion. Default: all of them. */
    candidatePool?: number;
}

export interface HybridHit {
    id: string;
    text: string;
    /** Fused RRF score (pre-rerank), times the ranking-signal factor when signals are on. */
    score: number;
}
