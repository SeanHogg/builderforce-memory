/**
 * vectorMath.ts — the vector primitives every dense index shares: unit-normalise,
 * dot product and input validation. One implementation of each.
 */

export interface UnitOptions {
    /**
     * How far from unit norm (|‖v‖² − 1|) a vector may be and still be taken as already
     * normalised, and copied as-is. Default 0: every non-zero vector is divided by its
     * norm. The knowledge index passes 1e-3 so a last-bit difference between two hosts'
     * embeddings is not amplified by a renormalisation.
     */
    tolerance?: number;
    /**
     * Hand back `v` itself when it is a Float32Array that needs no normalising. For a caller that only reads the vector and
     * holds many of them: a second copy of 80,000 vectors 2,560 wide is 819 MB.
     */
    share?: boolean;
}

/** A unit-norm Float32 copy of `v` (or `v` itself, {@link UnitOptions.share}). A zero vector stays zero. */
export function toUnit(v: ArrayLike<number>, options?: UnitOptions): Float32Array {
    const tolerance = options?.tolerance ?? 0;
    let sum = 0;
    for (let i = 0; i < v.length; i++) sum += v[i]! * v[i]!;
    const isUnit = sum === 0 || Math.abs(sum - 1) <= tolerance;
    if (isUnit && options?.share && v instanceof Float32Array) return v;
    const out = Float32Array.from(v);
    if (isUnit) return out;
    const norm = Math.sqrt(sum);
    for (let i = 0; i < out.length; i++) out[i] = out[i]! / norm;
    return out;
}

/** Dot product over the shorter length. */
export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
    const n = Math.min(a.length, b.length);
    let s = 0;
    for (let i = 0; i < n; i++) s += a[i]! * b[i]!;
    return s;
}

/** Throws unless `vector` is `dimensions` finite numbers. */
export function assertVector(vector: ArrayLike<number>, dimensions: number): void {
    if (vector.length !== dimensions) {
        throw new Error(`Vector index expects ${dimensions} dimensions, got ${vector.length}`);
    }
    for (let i = 0; i < dimensions; i++) {
        if (!Number.isFinite(vector[i])) throw new Error('Vector index received a non-finite component');
    }
}
