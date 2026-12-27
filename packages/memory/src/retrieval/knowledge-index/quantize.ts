/**
 * quantize.ts — int8 codes with one symmetric per-index scale.
 *
 * Graph traversal compares int8 codes with integer dot products. A sum of
 * int8×int8 products stays far inside 2^53, so it is exact in a JS number and
 * bit-identical on every platform — the float noise between a CPU and a WebGPU
 * embedding only matters where a component sits on a rounding boundary.
 *
 * The scale is fitted once (at the index's first compaction) and then fixed, so a
 * code never changes meaning while the index lives.
 */

import { toUnit as sharedToUnit } from '../dense/vectorMath.js';

/** Largest code magnitude; symmetric, so -128 is never produced. */
export const CODE_MAX = 127;

/** How far from unit norm a vector may be and still be taken as already normalised. */
const UNIT_TOLERANCE = 1e-3;

/**
 * A unit-norm Float32 copy of `v`. Every embedder behind the port already emits
 * L2-normalised vectors; those (|‖v‖² − 1| ≤ 1e-3) are copied as-is, so a
 * last-bit difference between two hosts' embeddings is not amplified by a
 * renormalisation. Anything else is normalised; a zero vector stays zero.
 *
 * The shared `toUnit` (`dense/vectorMath.ts`) with this index's tolerance fixed. One
 * argument, so it is safe to pass to `Array.prototype.map`.
 */
export function toUnit(v: ArrayLike<number>): Float32Array {
    return sharedToUnit(v, { tolerance: UNIT_TOLERANCE });
}

/** {@link toUnit}, but a vector that is already unit is handed back as it is, not copied. For a reader that never writes to it. */
export function unitView(v: ArrayLike<number>): Float32Array {
    return sharedToUnit(v, { tolerance: UNIT_TOLERANCE, share: true });
}

/** The larger of `soFar` and `v`'s largest component magnitude: one step of {@link fitScale}, for a caller that pauses between vectors. */
export function maxMagnitude(v: ArrayLike<number>, soFar: number): number {
    let maxAbs = soFar;
    for (let i = 0; i < v.length; i++) {
        const a = Math.abs(v[i]!);
        if (a > maxAbs) maxAbs = a;
    }
    return maxAbs;
}

/**
 * The symmetric scale for vectors whose largest component magnitude is `maxAbs`: CODE_MAX over it, rounded UP to 1/64
 * first so a little float noise in the maximum does not move the scale.
 */
export function scaleFor(maxAbs: number): number {
    return CODE_MAX / (Math.max(1, Math.ceil(maxAbs * 64)) / 64);
}

/** {@link scaleFor} a set of (normalised) vectors. */
export function fitScale(vectors: Iterable<ArrayLike<number>>): number {
    let maxAbs = 0;
    for (const v of vectors) maxAbs = maxMagnitude(v, maxAbs);
    return scaleFor(maxAbs);
}

/** int8 codes of `v` at `scale`, clamped to ±CODE_MAX. */
export function quantize(v: ArrayLike<number>, scale: number): Int8Array {
    const out = new Int8Array(v.length);
    for (let i = 0; i < v.length; i++) {
        const q = Math.round(v[i]! * scale);
        out[i] = q > CODE_MAX ? CODE_MAX : q < -CODE_MAX ? -CODE_MAX : q;
    }
    return out;
}

/**
 * Exact integer dot product of two code vectors. Four products a step in int32 arithmetic: about 1.5 times as fast as one
 * float product a step, and the same integer up to 133,000 dimensions (2^31 / 127²).
 */
export function dotInt8(a: Int8Array, b: Int8Array): number {
    const n = a.length < b.length ? a.length : b.length;
    const whole = n - (n % 4);
    let dot = 0;
    let i = 0;
    for (; i < whole; i += 4) {
        // Individual int8 products are exact. Only the accumulator needs int32 coercion.
        dot = (dot + a[i]! * b[i]! + a[i + 1]! * b[i + 1]! + a[i + 2]! * b[i + 2]! + a[i + 3]! * b[i + 3]!) | 0;
    }
    for (; i < n; i++) dot += a[i]! * b[i]!;
    return dot;
}

/** The norm of a code vector: an exact integer under IEEE `sqrt`. */
export function normInt8(a: Int8Array): number {
    return Math.sqrt(dotInt8(a, a));
}

/**
 * Cosine of two code vectors: an exact integer dot over exact integer norms, then
 * IEEE `sqrt` and division — both correctly rounded, so the result is the same
 * everywhere. 0 when either is a zero vector. A caller that scores one vector many times passes the norms it kept.
 */
export function cosineInt8(a: Int8Array, b: Int8Array, normA = normInt8(a), normB = normInt8(b)): number {
    const denom = normA * normB;
    return denom === 0 ? 0 : dotInt8(a, b) / denom;
}
