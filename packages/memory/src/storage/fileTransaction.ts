/**
 * storage/fileTransaction.ts – The {@link StorageTransaction} the node-file
 * adapter hands to a unit of work: direct reads/writes on the in-memory
 * document, plus lazily rebuilt key/tag indexes over its facts.
 */

import {
    FACT_KEY_INDEX,
    FACT_TAG_INDEX,
    type JournalEntry,
    type MetaCounters,
    type StorageStoreName,
    type StorageTransaction,
    type StoredFactRecord,
    type TombstoneRecord,
} from './types.js';

/** The on-disk document shape. Versioned so future migrations are explicit. */
export interface NodeFileDocument {
    formatVersion: 1;
    facts: StoredFactRecord[];
    tombstones: TombstoneRecord[];
    journal: JournalEntry[];
    meta: MetaCounters;
}

export function emptyDocument(): NodeFileDocument {
    return {
        formatVersion: 1,
        facts: [],
        tombstones: [],
        journal: [],
        meta: { key: 'counters', seq: 0, revision: 0, opSeq: 0 },
    };
}

export class FileTransaction implements StorageTransaction {
    /** Lazy key/tag indexes over the in-memory document. Rebuilt after mutations. */
    private _indexDirty = true;
    private readonly _byKey = new Map<string, StoredFactRecord[]>();
    private readonly _byTag = new Map<string, StoredFactRecord[]>();

    // A read followed by a write to the same key needs just one position.
    // Build the full index only if the transaction touches another key.
    private readonly _positions = new Map<StorageStoreName, Map<string, number> | { id: string; index: number }>();

    constructor(private readonly _doc: NodeFileDocument) {}

    private _position(store: Exclude<StorageStoreName, 'meta'>, id: string): number {
        let positions = this._positions.get(store);
        if (positions === undefined) {
            const field = this._idField(store);
            const index = this._table(store).findIndex(row => row[field] === id);
            this._positions.set(store, { id, index });
            return index;
        }
        if (!(positions instanceof Map)) {
            if (positions.id === id) return positions.index;
            positions = new Map();
            const field = this._idField(store);
            const table = this._table(store);
            for (let i = 0; i < table.length; i++) {
                const key = table[i]![field]!;
                if (!positions.has(key)) positions.set(key, i);
            }
            this._positions.set(store, positions);
        }
        return positions.get(id) ?? -1;
    }

    private _table(store: StorageStoreName): Array<{ id?: string; opId?: string; key?: string }> {
        return this._doc[store] as unknown as Array<{ id?: string; opId?: string; key?: string }>;
    }

    /** The id field of a table store (`meta` is the singleton and never reaches here). */
    private _idField(store: Exclude<StorageStoreName, 'meta'>): 'id' | 'opId' {
        return store === 'journal' ? 'opId' : 'id';
    }

    // `meta` is ONE counters record on disk (`doc.meta`), not an array: the other stores
    // are tables keyed by their id field, `meta` is a singleton keyed 'counters'.
    async get<T>(store: StorageStoreName, id: string): Promise<T | undefined> {
        if (store === 'meta') return (this._doc.meta?.key === id ? this._doc.meta : undefined) as T | undefined;
        return this._table(store)[this._position(store, id)] as T | undefined;
    }
    async count(store: StorageStoreName): Promise<number> {
        if (store === 'meta') return this._doc.meta ? 1 : 0;
        return this._table(store).length;
    }
    async getAll<T>(store: StorageStoreName): Promise<T[]> {
        if (store === 'meta') return (this._doc.meta ? [this._doc.meta] : []) as unknown as T[];
        return this._table(store).slice() as unknown as T[];
    }
    async put(store: StorageStoreName, value: unknown): Promise<void> {
        if (store === 'meta') {
            this._doc.meta = value as MetaCounters;
            return;
        }
        this._putRow(store, value);
    }
    async putMany(store: Exclude<StorageStoreName, 'meta'>, values: readonly unknown[]): Promise<void> {
        for (const value of values) this._putRow(store, value);
    }
    private _putRow(store: Exclude<StorageStoreName, 'meta'>, value: unknown): void {
        const f = this._idField(store);
        const table = this._table(store);
        const id = (value as Record<string, string>)[f]!;
        const idx = this._position(store, id);
        if (idx >= 0) table[idx] = value as never;
        else {
            const positions = this._positions.get(store)!;
            if (positions instanceof Map) positions.set(id, table.length);
            else positions.index = table.length;
            table.push(value as never);
        }
        if (store === 'facts') this._indexDirty = true;
    }
    async delete(store: StorageStoreName, id: string): Promise<void> {
        if (store === 'meta') {
            if (this._doc.meta?.key === id) this._doc.meta = emptyDocument().meta;
            return;
        }
        const idx = this._position(store, id);
        if (idx < 0) return;
        this._table(store).splice(idx, 1);
        this._positions.delete(store);
        if (store === 'facts') this._indexDirty = true;
    }
    async deleteMany(store: Exclude<StorageStoreName, 'meta'>, ids: readonly string[]): Promise<void> {
        const table = this._table(store);
        if (!ids.length || !table.length) return;
        const remove = new Set(ids);
        const field = this._idField(store);
        let write = 0;
        for (const row of table) {
            if (!remove.has(row[field]!)) table[write++] = row;
        }
        table.length = write;
        this._positions.delete(store);
        if (store === 'facts') this._indexDirty = true;
    }

    async getByIndex<T>(store: StorageStoreName, indexName: string, query: string): Promise<T[] | undefined> {
        if (store !== 'facts') return undefined;
        if (indexName !== FACT_KEY_INDEX && indexName !== FACT_TAG_INDEX) return undefined;
        this._ensureFactIndexes();
        const hits = indexName === FACT_KEY_INDEX
            ? this._byKey.get(query)
            : this._byTag.get(query);
        return (hits ?? []).slice() as T[];
    }

    private _ensureFactIndexes(): void {
        if (!this._indexDirty) return;
        this._byKey.clear();
        this._byTag.clear();
        for (const fact of this._doc.facts) {
            const keyHits = this._byKey.get(fact.key);
            if (keyHits) keyHits.push(fact);
            else this._byKey.set(fact.key, [fact]);
            for (const tag of fact.tags ?? []) {
                const tagHits = this._byTag.get(tag);
                if (tagHits) tagHits.push(fact);
                else this._byTag.set(tag, [fact]);
            }
        }
        this._indexDirty = false;
    }
}
