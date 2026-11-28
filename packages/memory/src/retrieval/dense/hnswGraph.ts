/**
 * hnswGraph.ts — the ONE HNSW graph engine (Hierarchical Navigable Small World).
 *
 * Everything that walks an HNSW graph over vectors in this package runs on this class:
 * the `HnswIndex` facade (`retrieval/hnsw.ts`: hashed levels, cosine over any numeric
 * vector, the canonical build the knowledge index's CSR graph is made from) and the
 * `VectorIndex` adapter (`hnswIndex.ts`: unit vectors, seeded levels, tombstones). What
 * differs between them is a {@link GraphPolicy}, never a second graph walk.
 *
 * The engine owns the graph: nodes, layered links, insertion, the greedy descent, the
 * best-first layer search (heap frontiers) and neighbour pruning. It does NOT own
 * deletion — a host that tombstones passes an `accept` predicate to {@link search}
 * (the filter is applied while results are collected, so a selective filter still
 * yields up to `k` hits) and rebuilds from {@link snapshot} when it compacts.
 *
 * Determinism: a build depends only on the policy, the vectors and the insertion order.
 * Candidates carry a sequence number, so ties on distance resolve to the earlier-seen
 * candidate regardless of heap shape.
 */

import { BinaryHeap } from './binaryHeap.js';

export interface GraphPolicy<V> {
    /** Distance between two vectors; smaller is nearer. */
    distance(a: V, b: V): number;
    /** The level of a node being inserted (called once per insert, in insertion order). */
    levelOf(id: string): number;
    /** Nearer-first total order for finished candidate lists (neighbour selection, pruning, results). */
    order(distA: number, idA: string, distB: number, idB: string): number;
}

export interface GraphParams {
    M: number;
    efConstruction: number;
}

export interface GraphMatch {
    node: number;
    dist: number;
}

/** A read-only view of the built graph, for a consumer that stores it elsewhere (CSR). */
export interface HnswGraphView {
    /** Node ids, by node index (insertion order). */
    ids: readonly string[];
    /** neighbours[node][layer] = node indices. */
    neighbours: ReadonlyArray<ReadonlyArray<readonly number[]>>;
    entry: number;
    maxLayer: number;
}

/** Everything needed to rebuild an identical engine (see {@link HnswGraph.restore}). */
export interface GraphState<V> {
    ids: string[];
    vectors: V[];
    links: number[][][];
    entry: number;
    maxLayer: number;
}

interface Cand {
    node: number;
    dist: number;
    seq: number;
}

const nearer = (a: Cand, b: Cand) => a.dist < b.dist || (a.dist === b.dist && a.seq < b.seq);
const farther = (a: Cand, b: Cand) => a.dist > b.dist || (a.dist === b.dist && a.seq < b.seq);

export class HnswGraph<V> {
    private _ids: string[] = [];
    private _vectors: V[] = [];
    private _links: number[][][] = [];
    private _entry = -1;
    private _maxLayer = -1;

    constructor(
        private readonly _policy: GraphPolicy<V>,
        private readonly _params: GraphParams,
        state?: GraphState<V>,
    ) {
        if (state) {
            this._ids = state.ids.slice();
            this._vectors = state.vectors.slice();
            this._links = state.links.map((layers) => layers.map((l) => l.slice()));
            this._entry = state.entry;
            this._maxLayer = state.maxLayer;
        }
    }

    get size(): number { return this._ids.length; }
    get entry(): number { return this._entry; }
    get maxLayer(): number { return this._maxLayer; }
    idAt(node: number): string { return this._ids[node]!; }
    vectorAt(node: number): V { return this._vectors[node]!; }

    clear(): void {
        this._ids = [];
        this._vectors = [];
        this._links = [];
        this._entry = -1;
        this._maxLayer = -1;
    }

    /** The graph, by node index — what a CSR store and pruning read. */
    view(): HnswGraphView {
        return { ids: this._ids, neighbours: this._links, entry: this._entry, maxLayer: this._maxLayer };
    }

    /** A deep copy of the graph's state. */
    snapshot(): GraphState<V> {
        return {
            ids: this._ids.slice(),
            vectors: this._vectors.slice(),
            links: this._links.map((layers) => layers.map((l) => l.slice())),
            entry: this._entry,
            maxLayer: this._maxLayer,
        };
    }

    /** Inserts a vector under a new node index (the caller keeps ids unique) and returns it. */
    insert(id: string, vector: V): number {
        const { M, efConstruction } = this._params;
        const layer = this._policy.levelOf(id);
        const node = this._ids.length;
        this._ids.push(id);
        this._vectors.push(vector);
        this._links.push(Array.from({ length: layer + 1 }, () => [] as number[]));

        if (this._entry === -1) {
            this._entry = node;
            this._maxLayer = layer;
            return node;
        }

        let ep = this._entry;
        for (let lc = this._maxLayer; lc > layer; lc--) ep = this._greedyClosest(vector, ep, lc);

        for (let lc = Math.min(layer, this._maxLayer); lc >= 0; lc--) {
            const candidates = this._searchLayer(vector, ep, efConstruction, lc);
            const cap = this._capOf(lc);
            const selected = candidates.slice(0, M).map((c) => c.node);
            this._links[node]![lc] = selected.slice();
            // Reverse links, pruning each neighbour back to its cap.
            for (const n of selected) {
                const layers = this._links[n]!;
                const list = layers[lc] ?? (layers[lc] = []);
                list.push(node);
                if (list.length > cap) this._prune(n, lc, cap);
            }
            ep = candidates[0]?.node ?? ep;
        }

        if (layer > this._maxLayer) {
            this._maxLayer = layer;
            this._entry = node;
        }
        return node;
    }

    /**
     * The `k` nearest nodes (policy order) among those `accept` admits. The layer-0 beam is
     * `max(ef, k)` wide and keeps exploring until it holds that many ACCEPTED results, so an
     * extremely selective filter degrades towards a full traversal rather than returning short.
     */
    search(query: V, k: number, ef: number, accept?: (node: number) => boolean): GraphMatch[] {
        if (this._entry === -1 || k <= 0) return [];
        let ep = this._entry;
        for (let lc = this._maxLayer; lc > 0; lc--) ep = this._greedyClosest(query, ep, lc);
        return this._searchLayer(query, ep, Math.max(ef, k), 0, accept).slice(0, k);
    }

    private _capOf(layer: number): number {
        return layer === 0 ? this._params.M * 2 : this._params.M;
    }

    private _dist(q: V, node: number): number {
        return this._policy.distance(q, this._vectors[node]!);
    }

    /** Nearest first by the policy order. */
    private _byOrder = (a: GraphMatch, b: GraphMatch): number =>
        this._policy.order(a.dist, this._ids[a.node]!, b.dist, this._ids[b.node]!);

    /** Greedy hill-climb to the single closest node to `q` on layer `lc`. */
    private _greedyClosest(q: V, start: number, lc: number): number {
        let best = start;
        let bestDist = this._dist(q, best);
        let improved = true;
        while (improved) {
            improved = false;
            for (const n of this._links[best]![lc] ?? []) {
                const d = this._dist(q, n);
                if (d < bestDist) {
                    bestDist = d;
                    best = n;
                    improved = true;
                }
            }
        }
        return best;
    }

    /** ef-search on one layer: a bounded best-first expansion, results nearest-first. */
    private _searchLayer(q: V, entry: number, ef: number, lc: number, accept?: (node: number) => boolean): GraphMatch[] {
        const visited = new Set<number>([entry]);
        const frontier = new BinaryHeap<Cand>(nearer);
        const results = new BinaryHeap<Cand>(farther);
        let seq = 0;
        const first: Cand = { node: entry, dist: this._dist(q, entry), seq: seq++ };
        frontier.push(first);
        if (!accept || accept(entry)) results.push(first);

        while (frontier.size > 0) {
            const cur = frontier.pop()!;
            const worst = results.peek();
            if (worst && results.size >= ef && cur.dist > worst.dist) break;
            for (const n of this._links[cur.node]![lc] ?? []) {
                if (visited.has(n)) continue;
                visited.add(n);
                const c: Cand = { node: n, dist: this._dist(q, n), seq: seq++ };
                const bar = results.peek();
                if (results.size < ef || !bar || c.dist < bar.dist) {
                    frontier.push(c);
                    if (!accept || accept(n)) {
                        results.push(c);
                        if (results.size > ef) results.pop();
                    }
                }
            }
        }
        return results.toArray().map((c) => ({ node: c.node, dist: c.dist })).sort(this._byOrder);
    }

    /** Keep only the `cap` nearest neighbours of `node` on layer `lc`. */
    private _prune(node: number, lc: number, cap: number): void {
        const own = this._vectors[node]!;
        const ranked = this._links[node]![lc]!.map((n) => ({ node: n, dist: this._policy.distance(own, this._vectors[n]!) }));
        this._links[node]![lc] = ranked.sort(this._byOrder).slice(0, cap).map((r) => r.node);
    }
}
