/**
 * vectorstore/errors.ts — the typed failure of a vector the store's dense index cannot hold
 * or compare, so a caller can tell "your embedder changed" from a bug.
 */

export type VectorDimensionReason = 'length' | 'non-finite';

/**
 * A vector whose length differs from the store's fixed dimensions, or that carries a
 * non-finite component. `expected` is the store's dimensions, `actual` the offending length.
 */
export class VectorDimensionError extends Error {
    constructor(
        readonly expected: number,
        readonly actual: number,
        readonly reason: VectorDimensionReason = 'length',
        /** The record id for an upsert; undefined for a query vector. */
        readonly recordId?: string,
    ) {
        super(
            reason === 'length'
                ? `Vector store expects ${expected} dimensions, got ${actual}${recordId !== undefined ? ` (record "${recordId}")` : ''}`
                : `Vector store received a non-finite component${recordId !== undefined ? ` (record "${recordId}")` : ''}`,
        );
        this.name = 'VectorDimensionError';
    }
}
