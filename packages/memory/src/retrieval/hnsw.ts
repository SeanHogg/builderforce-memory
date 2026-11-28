/**
 * hnsw.ts — `HnswIndex`, the insert-only, canonically-buildable HNSW view over the shared
 * {@link HnswGraph} engine (`dense/hnswGraph.ts`).
 *
 * Recall over the fact store was an O(N) cosine scan per query, so the "lifetime of
 * always-current knowledge" thesis hit a wall around ~10⁴ facts. HNSW gives O(log N)
 * expected query time with high recall. For small sets an exact scan is both simpler and
 * faster, so callers use {@link denseSearch} which switches to HNSW only above a threshold.
 *
 * Distance is cosine similarity over any numeric vector (a float embedding, or int8 codes);
 * the graph stores `1 - cos` as the metric so "nearer" is "smaller".
 *
 * Determinism: a node's level is {@link levelOf} its id — a geometric draw from the id's
 * sha-256, never a sequential RNG — and every ordering (candidates, pruning, results) is
 * score then id, quantized. So the graph depends only on the vectors and the insertion
 * order, and {@link HnswIndex.canonicalBuild} (id-sorted inserts) removes the latter: the
 * same set of (id, vector) gives the same graph whatever order it arrived in. The level
 * source is injectable (`HnswOptions.levelOf`); the sha-256 default is what the knowledge
 * index's persisted CSR graph is built from.
 */

import { cosineSimilarity } from '../similarity/index.js';
import { compareScoreThenId, compareDenseHits, compareIds, DENSE_SCORE_QUANTUM } from './order.js';
import { sha256 } from './knowledge-index/sha256.js';
import { HnswGraph, type GraphPolicy, type HnswGraphView } from './dense/hnswGraph.js';
import { HNSW_DEFAULTS, resolveGraphParams, type HnswOptions } from './dense/hnswOptions.js';

export type { HnswOptions } from './dense/hnswOptions.js';
export type { HnswGraphView } from './dense/hnswGraph.js';

export interface SearchHit {
    id: string;
    /** Cosine similarity to the query (higher = closer). */
    score: number;
}

/** Any numeric vector: a float embedding, or int8 codes (cosine over codes is exact). */
export type HnswVector = ArrayLike<number>;

/**
 * The HNSW level of `id`: a geometric draw with P(level ≥ L) = M^-L, taken from the
 * eight 32-bit words of sha-256(id) — each word below 2^32 / M is one more level.
 * Integer-only, so it is the same on every platform and independent of insertion.
 */
export function levelOf(id: string, M: number): number {
    const h = sha256(id);
    const view = new DataView(h.buffer, h.byteOffset, h.byteLength);
    const threshold = 0x1_0000_0000 / M;
    let level = 0;
    while (level < 8 && view.getUint32(level * 4) < threshold) level++;
    return level;
}

/** The hashed level source for `M` — pass as `HnswOptions.levelOf` to get the facade's levels in an adapter. */
export const hashedLevels = (M: number = HNSW_DEFAULTS.M): ((id: string) => number) => {
    const m = Math.max(2, M);
    return (id) => levelOf(id, m);
};

export class HnswIndex {
    private readonly _graph: HnswGraph<HnswVector>;
    private readonly _idToNode = new Map<string, number>();
    private readonly _efS: number;

    constructor(opts: HnswOptions = {}) {
        const params = resolveGraphParams(opts);
        this._efS = Math.max(1, opts.efSearch ?? HNSW_DEFAULTS.efSearch);
        const policy: GraphPolicy<HnswVector> = {
            distance: (a, b) => 1 - cosineSimilarity(a, b),
            levelOf: opts.levelOf ?? hashedLevels(params.M),
            order: (da, ia, db, ib) => compareScoreThenId(1 - da, ia, 1 - db, ib, DENSE_SCORE_QUANTUM),
        };
        this._graph = new HnswGraph(policy, params);
    }

    /**
     * Builds an index by inserting `items` in id order — the canonical build. The
     * same (id, vector) set yields the same graph regardless of the input order.
     * Ids are unique; for a duplicated id the first in input order wins.
     */
    static canonicalBuild(items: ReadonlyArray<{ id: string; vector: HnswVector }>, opts?: HnswOptions): HnswIndex {
        const index = new HnswIndex(opts);
        const sorted = items.map((it, i) => ({ it, i }))
            .sort((a, b) => compareIds(a.it.id, b.it.id) || a.i - b.i);
        for (const { it } of sorted) index.add(it.id, it.vector);
        return index;
    }

    get size(): number {
        return this._graph.size;
    }

    has(id: string): boolean {
        return this._idToNode.has(id);
    }

    /** The built graph, by node index — what a CSR store and pruning read. */
    graph(): HnswGraphView {
        return this._graph.view();
    }

    /** Insert a vector. Ids are unique — re-adding a known id is ignored. */
    add(id: string, vector: HnswVector): void {
        if (this._idToNode.has(id)) return;
        this._idToNode.set(id, this._graph.insert(id, vector));
    }

    /** Top-k nearest by cosine similarity (descending; equal scores by id). */
    search(query: HnswVector, k: number, ef = this._efS): SearchHit[] {
        return this._graph.search(query, k, ef).map((m) => ({ id: this._graph.idAt(m.node), score: 1 - m.dist }));
    }

    clear(): void {
        this._graph.clear();
        this._idToNode.clear();
    }
}

/**
 * Dense KNN with an exact-scan fast path: below `threshold` candidates a linear
 * cosine scan is simpler and faster; at/above it, build an HNSW index (the
 * canonical, id-ordered build) and query it. Returned hits are in
 * {@link compareDenseHits} order. Pure given its inputs, and independent of their order.
 */
export function denseSearch(
    query: Float32Array,
    items: Array<{ id: string; vector: Float32Array }>,
    k: number,
    threshold = 256,
    hnsw?: HnswOptions,
): SearchHit[] {
    if (items.length === 0 || k <= 0) return [];
    if (items.length < threshold) {
        return items
            .map((it) => ({ id: it.id, score: cosineSimilarity(query, it.vector) }))
            .sort(compareDenseHits)
            .slice(0, k);
    }
    return HnswIndex.canonicalBuild(items, hnsw).search(query, k);
}
