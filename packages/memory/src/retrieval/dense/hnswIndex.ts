/**
 * hnswIndex.ts — the HNSW adapter behind the `VectorIndex` port, on the shared
 * {@link HnswGraph} engine.
 *
 * - Metric: dot product of unit vectors (= cosine); "nearer" is a larger score.
 * - Levels: a seeded RNG whose state is persisted (or any injected `levelOf`), so a build
 *   depends only on the seed and the insertion order.
 * - Delete: tombstone. A tombstoned node still routes searches (it keeps the graph
 *   connected) but is never returned. When tombstones exceed `compactRatio` of all nodes
 *   the graph is rebuilt from the live nodes (`compact()`).
 * - Filter: applied while the engine collects results, so a selective filter still yields
 *   up to `k` hits.
 */

import { compareScoreThenId, LEXICAL_SCORE_QUANTUM } from '../order.js';
import { HnswGraph, type GraphPolicy } from './hnswGraph.js';
import { HNSW_DEFAULTS, resolveGraphParams, type HnswOptions } from './hnswOptions.js';
import { seededLevels } from './seededLevels.js';
import { assertVector, dot, toUnit } from './vectorMath.js';
import type { SerializedHnswIndex, VectorFilter, VectorHit, VectorIndex } from './vectorIndex.js';

export interface HnswVectorIndex extends VectorIndex {
    readonly kind: 'hnsw';
    /** Tombstoned nodes still occupying the graph. */
    readonly tombstones: number;
    /** Rebuild the graph from live nodes, dropping tombstones. */
    compact(): void;
}

export function hnswIndex(dimensions: number, options: HnswOptions = {}, restore?: SerializedHnswIndex): HnswVectorIndex {
    const params = resolveGraphParams(options, restore);
    const efSearch = options.efSearch ?? restore?.efSearch ?? HNSW_DEFAULTS.efSearch;
    const seed = restore?.seed ?? options.seed ?? HNSW_DEFAULTS.seed;
    const compactRatio = options.compactRatio ?? HNSW_DEFAULTS.compactRatio;
    const quantum = options.quantum ?? LEXICAL_SCORE_QUANTUM;
    const levels = seededLevels(seed, params.M, restore?.rngState);
    const policy: GraphPolicy<Float32Array> = {
        distance: (a, b) => 1 - dot(a, b),
        levelOf: options.levelOf ?? (() => levels.next()),
        order: (da, ia, db, ib) => compareScoreThenId(1 - da, ia, 1 - db, ib, quantum),
    };

    let graph = new HnswGraph<Float32Array>(policy, params);
    let deleted = new Set<number>();
    let byId = new Map<string, number>();

    if (restore) {
        if (restore.dimensions !== dimensions || restore.vectors.length !== restore.ids.length * dimensions) {
            throw new Error('Serialized HNSW index does not match the requested dimensions');
        }
        graph = new HnswGraph(policy, params, {
            ids: restore.ids,
            vectors: restore.ids.map((_, i) => restore.vectors.slice(i * dimensions, (i + 1) * dimensions)),
            links: restore.neighbours,
            entry: restore.entry,
            maxLayer: restore.entry < 0 ? -1 : restore.maxLayer,
        });
        deleted = new Set(restore.deleted);
        restore.ids.forEach((id, node) => {
            if (!deleted.has(node)) byId.set(id, node);
        });
    }

    const reset = (): void => {
        graph.clear();
        deleted = new Set();
        byId = new Map();
    };

    function compact(): void {
        if (deleted.size === 0) return;
        const live: Array<[string, Float32Array]> = [];
        for (let node = 0; node < graph.size; node++) if (!deleted.has(node)) live.push([graph.idAt(node), graph.vectorAt(node)]);
        reset();
        for (const [id, vector] of live) byId.set(id, graph.insert(id, vector));
    }

    function removeId(id: string): boolean {
        const node = byId.get(id);
        if (node === undefined) return false;
        byId.delete(id);
        deleted.add(node);
        if (byId.size === 0) reset();
        else if (deleted.size > compactRatio * graph.size) compact();
        return true;
    }

    return {
        kind: 'hnsw',
        dimensions,
        get size() {
            return byId.size;
        },
        get tombstones() {
            return deleted.size;
        },
        add(id, vector) {
            assertVector(vector, dimensions);
            const unit = toUnit(vector);
            removeId(id);
            byId.set(id, graph.insert(id, unit));
        },
        remove: removeId,
        search(query, k, filter?: VectorFilter): VectorHit[] {
            if (k <= 0 || byId.size === 0) return [];
            assertVector(query, dimensions);
            const q = toUnit(query);
            const found = graph.search(q, k, efSearch, (n) => !deleted.has(n) && (!filter || filter(graph.idAt(n))));
            const hits = found.map((m) => ({ id: graph.idAt(m.node), score: dot(graph.vectorAt(m.node), q) }));
            hits.sort((a, b) => compareScoreThenId(a.score, a.id, b.score, b.id, quantum));
            return hits.slice(0, k);
        },
        compact,
        serialize(): SerializedHnswIndex {
            const state = graph.snapshot();
            const flat = new Float32Array(state.ids.length * dimensions);
            state.vectors.forEach((v, i) => flat.set(v, i * dimensions));
            return {
                kind: 'hnsw',
                version: 1,
                dimensions,
                M: params.M,
                efConstruction: params.efConstruction,
                efSearch,
                seed,
                rngState: levels.state(),
                ids: state.ids,
                vectors: flat,
                levels: state.links.map((layers) => layers.length - 1),
                neighbours: state.links,
                deleted: [...deleted],
                entry: state.entry,
                maxLayer: Math.max(0, state.maxLayer),
            };
        },
    };
}

export function deserializeHnswIndex(data: SerializedHnswIndex, options: HnswOptions = {}): HnswVectorIndex {
    return hnswIndex(data.dimensions, options, data);
}
