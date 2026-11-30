/**
 * fingerprint.ts — the ONE embedding-fingerprint policy.
 *
 * A vector is only comparable with vectors made by the same model, the same revision of
 * the embed recipe, at the same width, pooled and normalised the same way. Every store
 * that keeps vectors (the knowledge index, the knowledge memory, a host's persisted
 * index, the cloud index) records the fingerprint that made them, and a stored
 * fingerprint that is not the current embedder's means the vectors are STALE: the owner
 * re-embeds, it never compares across the two.
 *
 * The fingerprint is the string `emb1|vendor|model|revision|dimension|pooling|l2|raw`.
 * It stays a string on `EmbedderPort` and in every stored format, so nothing already
 * written changes shape. A store with no fingerprint (written before this policy, or
 * built with no embedder) and a store whose fingerprint is not in this format load as
 * before and read as stale.
 *
 * This module is memory's because memory owns the vector stores' formats and every
 * consumer (the Worker API, the editor, the agent runtime) already depends on memory; a
 * model package would point the dependency the wrong way.
 */

/** How a model's per-token states become one vector. `vendor`: a hosted model's own choice. */
export type EmbeddingPooling = 'last-token' | 'cls' | 'mean' | 'vendor';

export interface EmbeddingFingerprint {
    /** Who runs the model (`bfi`, `cloudflare`). */
    vendor: string;
    /** The model's id as its catalog or vendor spells it. */
    model: string;
    /** The embed recipe's revision: a change to how text is prepared or pooled is a new one. */
    revision: string;
    dimension: number;
    pooling: EmbeddingPooling;
    /** Whether the producer returns unit vectors. */
    normalised: boolean;
}

/** The format's version tag — the first field of every fingerprint this module writes. */
export const EMBEDDING_FINGERPRINT_TAG = 'emb1';

const POOLINGS: readonly EmbeddingPooling[] = ['last-token', 'cls', 'mean', 'vendor'];
const SEPARATOR = '|';

function part(name: string, value: string): string {
    if (!value || value.includes(SEPARATOR) || value !== value.trim()) {
        throw new Error(`embedding fingerprint: ${name} must be a non-empty string without "${SEPARATOR}" or edge whitespace`);
    }
    return value;
}

/** The canonical string for `fp`. Throws on a malformed field — a fingerprint is never guessed. */
export function formatEmbeddingFingerprint(fp: EmbeddingFingerprint): string {
    if (!Number.isInteger(fp.dimension) || fp.dimension <= 0) throw new Error('embedding fingerprint: dimension must be a positive integer');
    if (!POOLINGS.includes(fp.pooling)) throw new Error(`embedding fingerprint: unknown pooling "${String(fp.pooling)}"`);
    return [
        EMBEDDING_FINGERPRINT_TAG,
        part('vendor', fp.vendor),
        part('model', fp.model),
        part('revision', fp.revision),
        String(fp.dimension),
        fp.pooling,
        fp.normalised ? 'l2' : 'raw',
    ].join(SEPARATOR);
}

/** The fields of a canonical fingerprint, or undefined for anything else (a legacy or foreign string). */
export function parseEmbeddingFingerprint(text: string | null | undefined): EmbeddingFingerprint | undefined {
    if (!text) return undefined;
    const fields = text.split(SEPARATOR);
    if (fields.length !== 7 || fields[0] !== EMBEDDING_FINGERPRINT_TAG) return undefined;
    const [, vendor, model, revision, dimension, pooling, norm] = fields as [string, string, string, string, string, string, string];
    const width = Number(dimension);
    if (!vendor || !model || !revision || !Number.isInteger(width) || width <= 0) return undefined;
    if (!POOLINGS.includes(pooling as EmbeddingPooling) || (norm !== 'l2' && norm !== 'raw')) return undefined;
    return { vendor, model, revision, dimension: width, pooling: pooling as EmbeddingPooling, normalised: norm === 'l2' };
}

/**
 * Where a store's vectors stand against the embedder that would read them.
 *   - `current`: the same fingerprint — comparable.
 *   - `missing`: the store recorded none (or there is no current embedder) — stale.
 *   - `legacy`: a different fingerprint that is not in this format (written before the policy) — stale.
 *   - `changed`: a different canonical fingerprint — stale.
 */
export type FingerprintStatus = 'current' | 'missing' | 'legacy' | 'changed';

export function fingerprintStatus(stored: string | null | undefined, current: string | null | undefined): FingerprintStatus {
    if (!stored || !current) return 'missing';
    if (stored === current) return 'current';
    return parseEmbeddingFingerprint(stored) && parseEmbeddingFingerprint(current) ? 'changed' : 'legacy';
}

/** True only when the stored vectors may be compared with the current embedder's. */
export function isFingerprintCurrent(stored: string | null | undefined, current: string | null | undefined): boolean {
    return fingerprintStatus(stored, current) === 'current';
}
