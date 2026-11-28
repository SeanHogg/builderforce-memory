/**
 * The dense-retrieval port. A store (the knowledge memory, `MemoryVectorStore`) talks only
 * to a `VectorIndex`; the exact scan (`exactIndex.ts`) and the approximate HNSW graph
 * (`hnswIndex.ts`) are adapters behind it, and `denseIndex.ts` picks between them.
 *
 * Contract: vectors are compared by cosine similarity. Adapters normalise on `add` and on
 * `search`, so callers may pass raw vectors. Results are sorted by score (desc) then id,
 * quantised by the index's `quantum`, so the exact adapter orders exactly as a scan.
 */

export interface VectorHit {
    id: string;
    /** Cosine similarity to the query (higher = closer). */
    score: number;
}

/** Chunk-level predicate applied DURING the search (never a post-filter over a fixed top-k). */
export type VectorFilter = (id: string) => boolean;

export type VectorIndexKind = 'exact' | 'hnsw';

export interface VectorIndex {
    readonly kind: VectorIndexKind;
    readonly dimensions: number;
    /** Live (non-deleted) vectors. */
    readonly size: number;
    /** Insert or replace `id`. Throws when the vector is not `dimensions` finite numbers. */
    add(id: string, vector: ArrayLike<number>): void;
    /** Delete `id`; false when it was not present. */
    remove(id: string): boolean;
    /** Top `k` live vectors passing `filter`, best first. */
    search(query: ArrayLike<number>, k: number, filter?: VectorFilter): VectorHit[];
    /** A structured-cloneable snapshot (IndexedDB-safe) that `deserializeVectorIndex` restores. */
    serialize(): SerializedVectorIndex;
}

export interface SerializedExactIndex {
    kind: 'exact';
    version: 1;
    dimensions: number;
    ids: string[];
    /** `ids.length * dimensions` floats, row-major. */
    vectors: Float32Array;
}

export interface SerializedHnswIndex {
    kind: 'hnsw';
    version: 1;
    dimensions: number;
    M: number;
    efConstruction: number;
    efSearch: number;
    seed: number;
    /** Current RNG state, so inserts after a restore continue the same sequence. */
    rngState: number;
    /** Node ids by node index (tombstoned nodes keep their slot). */
    ids: string[];
    vectors: Float32Array;
    levels: number[];
    /** neighbours[node][layer] = node indices. */
    neighbours: number[][][];
    /** Node indices that are tombstoned. */
    deleted: number[];
    entry: number;
    maxLayer: number;
}

export type SerializedVectorIndex = SerializedExactIndex | SerializedHnswIndex;
