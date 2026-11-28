/** Exact cosine scan behind the `VectorIndex` port. */

import { compareScoreThenId, LEXICAL_SCORE_QUANTUM } from '../order.js';
import { assertVector, dot, toUnit } from './vectorMath.js';
import type { SerializedExactIndex, VectorFilter, VectorHit, VectorIndex } from './vectorIndex.js';

export interface ExactVectorIndex extends VectorIndex {
    readonly kind: 'exact';
    /** Live entries in insertion order (the auto index replays them into HNSW). */
    entries(): IterableIterator<[string, Float32Array]>;
}

export interface ExactIndexOptions {
    /** Score quantum for tie-breaking (see `order.ts`). Default 1e-6. */
    quantum?: number | undefined;
}

export function exactIndex(dimensions: number, options: ExactIndexOptions = {}): ExactVectorIndex {
    const quantum = options.quantum ?? LEXICAL_SCORE_QUANTUM;
    const vectors = new Map<string, Float32Array>();
    return {
        kind: 'exact',
        dimensions,
        get size() {
            return vectors.size;
        },
        add(id, vector) {
            assertVector(vector, dimensions);
            vectors.delete(id); // a replaced id moves to the end, like a fresh insert
            vectors.set(id, toUnit(vector));
        },
        remove: (id) => vectors.delete(id),
        search(query, k, filter?: VectorFilter) {
            if (k <= 0 || vectors.size === 0) return [];
            assertVector(query, dimensions);
            const q = toUnit(query);
            const hits: VectorHit[] = [];
            for (const [id, v] of vectors) {
                if (filter && !filter(id)) continue;
                hits.push({ id, score: dot(v, q) });
            }
            hits.sort((a, b) => compareScoreThenId(a.score, a.id, b.score, b.id, quantum));
            return hits.slice(0, k);
        },
        entries: () => vectors.entries(),
        serialize(): SerializedExactIndex {
            const ids = [...vectors.keys()];
            const flat = new Float32Array(ids.length * dimensions);
            ids.forEach((id, row) => flat.set(vectors.get(id)!, row * dimensions));
            return { kind: 'exact', version: 1, dimensions, ids, vectors: flat };
        },
    };
}

export function deserializeExactIndex(data: SerializedExactIndex, options: ExactIndexOptions = {}): ExactVectorIndex {
    const index = exactIndex(data.dimensions, options);
    data.ids.forEach((id, row) => {
        index.add(id, data.vectors.subarray(row * data.dimensions, (row + 1) * data.dimensions));
    });
    return index;
}
