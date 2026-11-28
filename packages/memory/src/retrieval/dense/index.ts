/**
 * dense — the ONE dense-retrieval implementation: the `VectorIndex` port, its exact and
 * HNSW adapters, the auto-switching choice between them, and the graph engine, heap and
 * vector maths they share.
 */

export { BinaryHeap } from './binaryHeap.js';
export { toUnit, dot, assertVector } from './vectorMath.js';
export type { UnitOptions } from './vectorMath.js';
export { HnswGraph } from './hnswGraph.js';
export type { GraphPolicy, GraphParams, GraphMatch, GraphState, HnswGraphView } from './hnswGraph.js';
export { HNSW_DEFAULTS } from './hnswOptions.js';
export type { HnswOptions } from './hnswOptions.js';
export { exactIndex, deserializeExactIndex } from './exactIndex.js';
export type { ExactVectorIndex, ExactIndexOptions } from './exactIndex.js';
export { hnswIndex, deserializeHnswIndex } from './hnswIndex.js';
export type { HnswVectorIndex } from './hnswIndex.js';
export { createDenseIndex, autoIndex, deserializeVectorIndex, AUTO_INDEX_THRESHOLD } from './denseIndex.js';
export type { DenseIndexChoice, DenseIndexOptions } from './denseIndex.js';
export type {
    VectorIndex,
    VectorHit,
    VectorFilter,
    VectorIndexKind,
    SerializedVectorIndex,
    SerializedExactIndex,
    SerializedHnswIndex,
} from './vectorIndex.js';
