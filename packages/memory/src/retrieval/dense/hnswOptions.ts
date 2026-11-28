/**
 * hnswOptions.ts — the ONE option set for every HNSW build in the package: the
 * `HnswIndex` facade, the `VectorIndex` adapter and the stores built on them.
 */

export interface HnswOptions {
    /** Max neighbours per node on layers above 0 (layer 0 keeps 2M). Default 16. */
    M?: number;
    /** Candidate-list size while building. Default 200. */
    efConstruction?: number;
    /** Minimum candidate-list size while searching (raised to `k` when larger). Default 50. */
    efSearch?: number;
    /**
     * RNG seed for node levels in the `VectorIndex` adapter. Default 1. Ignored when
     * {@link levelOf} is given, and by the `HnswIndex` facade (whose levels are hashed).
     */
    seed?: number;
    /**
     * `VectorIndex` adapter: rebuild once tombstones exceed this fraction of nodes.
     * Default 0.3; above 1 disables.
     */
    compactRatio?: number;
    /**
     * The level source. Default: the adapter's seeded RNG, or the facade's sha-256 of the
     * id (`levelOf` in `hnsw.ts`), which is what keeps a canonical build byte-identical.
     */
    levelOf?: (id: string) => number;
    /** `VectorIndex` adapter: score quantum for tie-breaking (see `order.ts`). Default 1e-6. */
    quantum?: number;
}

export const HNSW_DEFAULTS = { M: 16, efConstruction: 200, efSearch: 50, seed: 1, compactRatio: 0.3 } as const;

/** The graph parameters with the floors every build applies (M ≥ 2, efConstruction ≥ M). */
export function resolveGraphParams(options: HnswOptions, restored?: { M: number; efConstruction: number }): { M: number; efConstruction: number } {
    const M = Math.max(2, restored?.M ?? options.M ?? HNSW_DEFAULTS.M);
    const efConstruction = Math.max(M, restored?.efConstruction ?? options.efConstruction ?? HNSW_DEFAULTS.efConstruction);
    return { M, efConstruction };
}
