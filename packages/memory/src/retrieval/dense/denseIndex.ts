/**
 * Choosing the dense index for a collection.
 *
 * `'auto'` (the default) starts as the exact scan, which is simplest and exact at small
 * sizes, and switches to HNSW once the collection grows past `threshold` vectors. The
 * switch replays the live vectors into a fresh HNSW graph exactly once and is invisible to
 * callers; the index never switches back (hysteresis, so a collection hovering at the
 * threshold does not rebuild repeatedly).
 */

import { deserializeExactIndex, exactIndex, type ExactVectorIndex } from './exactIndex.js';
import { deserializeHnswIndex, hnswIndex } from './hnswIndex.js';
import type { HnswOptions } from './hnswOptions.js';
import type { SerializedVectorIndex, VectorIndex } from './vectorIndex.js';

export const AUTO_INDEX_THRESHOLD = 20_000;

export type DenseIndexChoice = 'auto' | 'exact' | 'hnsw' | VectorIndex;

export interface DenseIndexOptions {
    /**
     * `'exact'` scan, `'hnsw'` graph, a custom `VectorIndex`, or `'auto'` (default):
     * exact until `indexThreshold` vectors, then one switch to HNSW. Whoever owns the
     * vectors persists those, not the index, so a fingerprint change cannot let stale
     * vectors in.
     */
    index?: DenseIndexChoice | undefined;
    /** `'auto'` switch point in vectors. Default {@link AUTO_INDEX_THRESHOLD}. */
    indexThreshold?: number | undefined;
    hnsw?: HnswOptions | undefined;
    /** Score quantum for tie-breaking, for both adapters (see `order.ts`). Default 1e-6. */
    quantum?: number | undefined;
}

export function createDenseIndex(dimensions: number, options: DenseIndexOptions = {}): VectorIndex {
    const choice = options.index ?? 'auto';
    if (typeof choice === 'object') return choice;
    const hnsw = withQuantum(options.hnsw, options.quantum);
    if (choice === 'exact') return exactIndex(dimensions, { quantum: options.quantum });
    if (choice === 'hnsw') return hnswIndex(dimensions, hnsw);
    return autoIndex(dimensions, options.indexThreshold ?? AUTO_INDEX_THRESHOLD, hnsw);
}

const withQuantum = (hnsw: HnswOptions | undefined, quantum: number | undefined): HnswOptions | undefined =>
    quantum === undefined ? hnsw : { quantum, ...hnsw };

export function autoIndex(dimensions: number, threshold: number, hnsw?: HnswOptions): VectorIndex {
    let current: VectorIndex = exactIndex(dimensions, { quantum: hnsw?.quantum });
    return {
        get kind() {
            return current.kind;
        },
        dimensions,
        get size() {
            return current.size;
        },
        add(id, vector) {
            current.add(id, vector);
            if (current.kind === 'exact' && current.size > threshold) {
                const next = hnswIndex(dimensions, hnsw);
                for (const [key, v] of (current as ExactVectorIndex).entries()) next.add(key, v);
                current = next;
            }
        },
        remove: (id) => current.remove(id),
        search: (query, k, filter) => current.search(query, k, filter),
        serialize: () => current.serialize(),
    };
}

/** Restore any serialized index (exact or HNSW). */
export function deserializeVectorIndex(data: SerializedVectorIndex, hnsw?: HnswOptions): VectorIndex {
    if (data.kind === 'exact') return deserializeExactIndex(data, { quantum: hnsw?.quantum });
    if (data.kind === 'hnsw') return deserializeHnswIndex(data, hnsw);
    throw new Error(`Unknown vector index kind: ${(data as { kind?: string }).kind}`);
}
