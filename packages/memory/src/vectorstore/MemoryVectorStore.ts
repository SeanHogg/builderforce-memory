/**
 * vectorstore/MemoryVectorStore.ts — the in-process reference adapter.
 *
 * It is the default store, the test double for every layer above it, and the
 * conformance benchmark a remote adapter is checked against. It is also the
 * honest answer for edge deployments (a Worker, a browser tab, an on-prem box)
 * where standing up a vector database is not on the table.
 *
 * Dense search is the package's ONE dense index (`retrieval/dense`), owned persistently
 * here because the store is queried repeatedly (the shared `denseSearch` helper rebuilds
 * per call, which is right for a one-shot rerank and wrong for a store):
 *   • an exact scan below `annThreshold` vectors, one switch to an HNSW graph at it;
 *   • deletes tombstone rather than rebuild; the graph compacts only once tombstones pass
 *     a share of it, amortising the cost;
 *   • the metadata/ACL filter is applied DURING the search, so a selective filter still
 *     fills the page — no over-fetch and no fallback scan.
 *
 * Dimension contract: the first embedded record fixes the dimensions. `upsert` validates the
 * WHOLE batch first and throws a {@link VectorDimensionError} (wrong length / non-finite
 * component) before storing or indexing anything, so a rejected batch leaves the store
 * unchanged. A dense `query` whose vector cannot be compared throws the same error — a
 * silent empty result would hide an embedder change; a store with no indexed vectors still
 * returns []. (The store has no telemetry sink, so throwing is the only way to report.)
 */

import { bm25Search } from '../retrieval/bm25.js';
import { createDenseIndex } from '../retrieval/dense/denseIndex.js';
import type { HnswOptions } from '../retrieval/dense/hnswOptions.js';
import type { VectorIndex } from '../retrieval/dense/vectorIndex.js';
import { hashedLevels } from '../retrieval/hnsw.js';
import { DENSE_SCORE_QUANTUM } from '../retrieval/order.js';
import { VectorDimensionError } from './errors.js';
import { combineFilters, matchesFilter } from './filter.js';
import type {
    AccessScope,
    MetadataFilter,
    UpsertResult,
    VectorMatch,
    VectorQuery,
    VectorRecord,
    VectorStore,
} from './types.js';

export interface MemoryVectorStoreOptions {
    /** Adapter name for telemetry. Default `'memory'`. */
    name?: string;
    /**
     * Record count at/above which dense search uses the HNSW graph instead of an
     * exact cosine scan. Below it, a scan is both simpler and faster. Default 256.
     */
    annThreshold?: number;
    /** HNSW construction parameters. */
    hnsw?: HnswOptions;
    /**
     * @deprecated No effect: the filter is applied during the graph search, so there is
     * nothing to over-fetch. Accepted so existing configuration keeps compiling.
     */
    filterOverfetch?: number;
    /**
     * Compact the graph once tombstoned nodes exceed this share of it. Default 0.2.
     */
    rebuildTombstoneRatio?: number;
}

export class MemoryVectorStore implements VectorStore {
    readonly name: string;

    private readonly _records = new Map<string, VectorRecord>();
    private readonly _annThreshold: number;
    private readonly _hnswOpts: HnswOptions;
    private readonly _rebuildRatio: number;

    /** Created on the first embedded record (its length fixes the dimensions). */
    private _index: VectorIndex | undefined;
    private _dimensions: number | undefined;

    constructor(opts: MemoryVectorStoreOptions = {}) {
        this.name = opts.name ?? 'memory';
        this._annThreshold = Math.max(1, opts.annThreshold ?? 256);
        this._hnswOpts = opts.hnsw ?? {};
        this._rebuildRatio = opts.rebuildTombstoneRatio ?? 0.2;
    }

    get size(): number { return this._records.size; }

    async upsert(records: readonly VectorRecord[]): Promise<UpsertResult> {
        // Atomic: the whole batch is checked before anything is stored or indexed.
        this._validateBatch(records);
        let upserted = 0;
        for (const record of records) {
            const previous = this._records.get(record.id);
            this._records.set(record.id, record);
            upserted += 1;

            // The index replaces a changed vector under an existing id (tombstoning the old
            // node), so search cannot return the stale neighbour; a record that lost its
            // vector leaves the index.
            if (record.vector) this._indexFor(record.vector.length).add(record.id, record.vector);
            else if (previous?.vector) this._index?.remove(record.id);
        }
        return { upserted, skipped: 0 };
    }

    async fetch(ids: readonly string[]): Promise<VectorRecord[]> {
        const out: VectorRecord[] = [];
        for (const id of ids) {
            const record = this._records.get(id);
            if (record) out.push(record);
        }
        return out;
    }

    async delete(ids: readonly string[]): Promise<number> {
        let removed = 0;
        for (const id of ids) {
            if (!this._records.delete(id)) continue;
            removed += 1;
            this._index?.remove(id);
        }
        return removed;
    }

    async deleteByFilter(filter: MetadataFilter, scope?: AccessScope): Promise<number> {
        const effective = combineFilters(filter, scope);
        const doomed = [...this._records.values()]
            .filter((r) => matchesFilter(r.metadata, effective))
            .map((r) => r.id);
        return this.delete(doomed);
    }

    async count(filter?: MetadataFilter, scope?: AccessScope): Promise<number> {
        const effective = combineFilters(filter, scope);
        if (!effective) return this._records.size;
        let n = 0;
        for (const record of this._records.values()) {
            if (matchesFilter(record.metadata, effective)) n += 1;
        }
        return n;
    }

    async query(query: VectorQuery): Promise<VectorMatch[]> {
        const topK = Math.max(1, query.topK ?? 10);
        const minScore = query.minScore ?? 0;
        const filter = combineFilters(query.filter, query.scope);

        if (!query.vector) {
            // No embedding: degrade to a filter-only listing rather than returning
            // nothing, so metadata-only lookups do not need a second code path.
            return this._visible(filter)
                .slice(0, topK)
                .map((r) => this._toMatch(r, 1, query.includeVectors));
        }

        const scored = this._denseScore(query.vector, topK, filter);
        return scored
            .filter((hit) => hit.score >= minScore)
            .map(({ record, score }) => this._toMatch(record, score, query.includeVectors));
    }

    /**
     * BM25 over the visible corpus. Present because lexical recall catches the
     * exact identifiers (error codes, SKUs, function names) that embeddings blur —
     * the failure mode enterprise RAG evaluations reliably surface.
     */
    async keywordSearch(query: VectorQuery): Promise<VectorMatch[]> {
        const text = query.text?.trim();
        if (!text) return [];

        const topK = Math.max(1, query.topK ?? 10);
        const filter = combineFilters(query.filter, query.scope);
        const visible = this._visible(filter);
        if (visible.length === 0) return [];

        const hits = bm25Search(text, visible.map((r) => ({ id: r.id, text: r.text })));
        const best = hits[0]?.score ?? 0;

        return hits.slice(0, topK).map((hit) => {
            const record = this._records.get(hit.id) as VectorRecord;
            // BM25 scores are unbounded; normalising against the top hit puts them
            // on the same [0,1] footing as cosine so fusion weights mean something.
            return this._toMatch(record, best > 0 ? hit.score / best : 0, query.includeVectors);
        });
    }

    private _denseScore(
        vector: Float32Array,
        topK: number,
        filter?: MetadataFilter,
    ): Array<{ record: VectorRecord; score: number }> {
        const index = this._index;
        if (!index) return [];
        this._assertVector(vector);
        const hits = index.search(vector, topK, (id) => {
            const record = this._records.get(id);
            // An id with no record is never returned (the index and the record map are kept in step).
            return record !== undefined && matchesFilter(record.metadata, filter);
        });
        const matched: Array<{ record: VectorRecord; score: number }> = [];
        for (const hit of hits) {
            const record = this._records.get(hit.id);
            if (record) matched.push({ record, score: hit.score });
        }
        return matched;
    }

    private _visible(filter?: MetadataFilter): VectorRecord[] {
        const all = [...this._records.values()];
        return filter ? all.filter((r) => matchesFilter(r.metadata, filter)) : all;
    }

    private _toMatch(record: VectorRecord, score: number, includeVectors?: boolean): VectorMatch {
        const match: VectorMatch = {
            id: record.id,
            text: record.text,
            score,
            metadata: record.metadata,
        };
        if (includeVectors && record.vector) match.vector = record.vector;
        return match;
    }

    /** Dimensions fixed by the index, or by the first embedded record when none exists yet. */
    private _validateBatch(records: readonly VectorRecord[]): void {
        let expected = this._dimensions;
        for (const record of records) {
            if (!record.vector) continue;
            expected ??= record.vector.length;
            this._assertVector(record.vector, record.id, expected);
        }
    }

    private _assertVector(vector: ArrayLike<number>, recordId?: string, expected = this._dimensions): void {
        if (expected === undefined) return;
        if (vector.length !== expected) throw new VectorDimensionError(expected, vector.length, 'length', recordId);
        for (let i = 0; i < expected; i++) {
            if (!Number.isFinite(vector[i])) throw new VectorDimensionError(expected, vector.length, 'non-finite', recordId);
        }
    }

    private _indexFor(dimensions: number): VectorIndex {
        this._dimensions = dimensions;
        this._index ??= createDenseIndex(dimensions, {
            index: 'auto',
            // Exact below `annThreshold` vectors, HNSW at it ('auto' switches ABOVE its threshold).
            indexThreshold: this._annThreshold - 1,
            quantum: DENSE_SCORE_QUANTUM,
            hnsw: {
                compactRatio: this._rebuildRatio,
                levelOf: hashedLevels(this._hnswOpts.M),
                ...this._hnswOpts,
            },
        });
        return this._index;
    }
}
