/**
 * seededLevels.ts — the sequential level source of the `VectorIndex` HNSW adapter.
 *
 * A mulberry32 RNG whose state is persisted with the index, so inserts after a restore
 * continue the same sequence. (The `HnswIndex` facade uses a different level source — the
 * sha-256 of the id — which is what keeps a canonical build independent of insertion order;
 * both plug into the engine as a `GraphPolicy.levelOf`.)
 */

export const MAX_LEVEL = 16;

export interface SeededLevels {
    /** The next level in the sequence. */
    next(): number;
    /** The RNG state to persist. */
    state(): number;
}

export function seededLevels(seed: number, M: number, restoredState?: number): SeededLevels {
    let rngState = (restoredState ?? seed) >>> 0;
    const levelScale = 1 / Math.log(Math.max(M, 2));
    const random = (): number => {
        rngState = (rngState + 0x6d2b79f5) >>> 0;
        let t = rngState;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    return {
        next: () => Math.min(MAX_LEVEL, Math.floor(-Math.log(1 - random()) * levelScale)),
        state: () => rngState,
    };
}
