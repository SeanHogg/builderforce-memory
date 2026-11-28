/**
 * hybridRank.ts — the fuse → signals → diversify → rerank half of the hybrid pipeline,
 * over arms that are ALREADY ranked.
 *
 * `hybridRetrieve` (`HybridRetriever.ts`) computes the two arms by brute force over a
 * candidate list; a store that keeps persistent indexes (the knowledge memory's inverted
 * index and dense index) computes them from those and calls this. Either way fusion, the
 * importance / recency signals, MMR and the rerank hook are THESE functions — never a copy.
 */

import { fuseHybridArms } from './weightedFusion.js';
import { reciprocalRankFusion, RRF_DEFAULT_K } from './fusion.js';
import { mmrSelect } from './mmr.js';
import { calculateTemporalDecayMultiplier } from './decay.js';
import { compareHits } from './order.js';
import { cosineSimilarity } from '../similarity/index.js';
import type { ItemReranker } from './rerank.js';
import type { HybridHit, HybridRetrieveOptions, RetrievalCandidate } from './hybridTypes.js';

const DAY_MS = 86_400_000;

export interface RankedArm {
    id: string;
    score: number;
}

/** The two rankings to fuse, each best first. */
export interface HybridArms {
    dense: readonly RankedArm[];
    sparse: readonly RankedArm[];
}

/**
 * The ranking-signal factor for one candidate: importance × recency decay.
 * Exactly 1 when neither signal is enabled, so the pipeline is unchanged.
 */
function signalFactor(c: RetrievalCandidate, opts: HybridRetrieveOptions, now: number): number {
    let f = 1;
    if (opts.importanceWeight) {
        const imp = Number.isFinite(c.importance) ? c.importance! : 0.5;
        f *= 0.5 + Math.max(0, Math.min(1, imp));
    }
    const halfLife = opts.recencyHalfLifeDays ?? 0;
    if (halfLife > 0 && Number.isFinite(c.timestamp)) {
        f *= calculateTemporalDecayMultiplier({ ageInDays: (now - c.timestamp!) / DAY_MS, halfLifeDays: halfLife });
    }
    return f;
}

function fuse(arms: { dense: readonly RankedArm[]; sparse: readonly RankedArm[] }, opts: HybridRetrieveOptions): RankedArm[] {
    if (opts.fusion === 'weighted') {
        return fuseHybridArms({
            vector: arms.dense,
            text: arms.sparse,
            vectorScoreOf: (hit) => Math.max(0, hit.score),
            textScoreOf: (hit) => hit.score / (1 + hit.score),
            merge: (hit, score) => ({ id: hit.id, score }),
            weights: {
                ...(opts.denseWeight === undefined ? {} : { vectorWeight: opts.denseWeight }),
                ...(opts.sparseWeight === undefined ? {} : { textWeight: opts.sparseWeight }),
            },
        });
    }
    return reciprocalRankFusion([
        { ids: arms.dense.map((hit) => hit.id), weight: opts.denseWeight ?? 1 },
        { ids: arms.sparse.map((hit) => hit.id), weight: opts.sparseWeight ?? 1 },
    ], opts.rrfK ?? RRF_DEFAULT_K);
}

/**
 * Fuses `arms`, applies the signals, optionally MMR-diversifies, and returns the best
 * `take` (default `topK`, 5). `candidateOf` resolves every id the arms mention.
 */
export function rankArms(
    arms: HybridArms,
    candidateOf: (id: string) => RetrievalCandidate,
    queryVector: Float32Array | undefined,
    opts: HybridRetrieveOptions = {},
    take: number = opts.topK ?? 5,
): HybridHit[] {
    const pool = opts.candidatePool;
    const fused = fuse(
        pool === undefined
            ? arms
            : { dense: arms.dense.slice(0, pool), sparse: arms.sparse.slice(0, pool) },
        opts,
    );
    if (fused.length === 0) return [];

    // Signals (importance × recency decay over the fused scores).
    const now = opts.now ?? Date.now();
    const factor = new Map(fused.map((f) => [f.id, signalFactor(candidateOf(f.id), opts, now)]));
    const weighted = fused
        .map((f) => ({ id: f.id, score: f.score * factor.get(f.id)! }))
        .sort(compareHits);

    // MMR over the weighted top, using whatever vectors we have.
    let orderedIds: string[];
    const queryVec = queryVector;
    if ((opts.rerank ?? true) && queryVec) {
        // A generous window so MMR has room to diversify.
        const window = weighted.slice(0, Math.max(take * 4, take));
        const mmrCands = window
            .map((f) => candidateOf(f.id))
            .filter((c): c is RetrievalCandidate & { vector: Float32Array } => !!c.vector && c.vector.length > 0);
        if (mmrCands.length > 0) {
            // Relevance is cosine to the query scaled by the same signal factor, so MMR
            // cannot undo the importance/recency weighting (factor 1 when off).
            const reranked = mmrSelect(mmrCands, {
                relevance: (c) => cosineSimilarity(queryVec, c.vector) * factor.get(c.id)!,
                similarity: (a, b) => cosineSimilarity(a.vector, b.vector),
                lambda: opts.mmrLambda ?? 0.7,
                topK: take,
                idOf: (c) => c.id,
            }).map((c) => c.id);
            // MMR only ranks the vectored subset; append any remaining ids after.
            const seen = new Set(reranked);
            orderedIds = [...reranked, ...weighted.map((f) => f.id).filter((id) => !seen.has(id))];
        } else {
            orderedIds = weighted.map((f) => f.id);
        }
    } else {
        orderedIds = weighted.map((f) => f.id);
    }

    const score = new Map(weighted.map((f) => [f.id, f.score]));
    return orderedIds
        .slice(0, take)
        .map((id) => ({ id, text: candidateOf(id).text, score: score.get(id)! }));
}

export interface HybridRerankOptions<T> {
    /** Maps a ranked hit to the item the reranker (and the caller) sees. Default: the hit itself. */
    project?: (hit: HybridHit) => T;
    /** Receives the best `topK × 4` fused hits; its result is cut to `topK`. */
    reranker?: ItemReranker<T>;
}

/**
 * {@link rankArms} followed by the optional rerank hook. With a hook the pipeline hands it a
 * `topK × 4` window (so it has room to promote) and cuts what it returns to `topK`.
 */
export async function rankArmsReranked<T = HybridHit>(
    arms: HybridArms,
    candidateOf: (id: string) => RetrievalCandidate,
    query: { text: string; vector?: Float32Array },
    opts: HybridRetrieveOptions & HybridRerankOptions<T> = {},
): Promise<T[]> {
    const topK = opts.topK ?? 5;
    const project = opts.project ?? ((hit: HybridHit) => hit as unknown as T);
    const reranker = opts.reranker;
    const hits = rankArms(arms, candidateOf, query.vector, opts, reranker ? Math.max(topK * 4, topK) : topK);
    const items = hits.map(project);
    if (!reranker) return items;
    return [...await reranker(query.text, items)].slice(0, topK);
}
