/**
 * knowledge-memory/embedderSpace.ts — "are these vectors comparable?".
 *
 * Vectors are only comparable within one embedder fingerprint and dimensionality. The space
 * is fixed when the store is created; an embedder that later reports a different identity
 * is out of space and its vectors are never mixed in.
 */

import type { TextEmbedder } from '../retrieval/embedder.js';

export interface EmbedderSpace {
    readonly fingerprint: string;
    readonly dimensions: number;
    /** The embedder still reports the identity the store was created with. */
    inSpace(): boolean;
    /** `vector` has the store's dimensions and only finite components. */
    validVector(vector: ArrayLike<number>): boolean;
}

export function embedderSpaceOf(embedder: TextEmbedder): EmbedderSpace {
    const { fingerprint, dimensions } = embedder;
    return {
        fingerprint,
        dimensions,
        inSpace: () => embedder.fingerprint === fingerprint && embedder.dimensions === dimensions,
        validVector: (vector) => vector.length === dimensions && Array.prototype.every.call(vector, Number.isFinite),
    };
}
