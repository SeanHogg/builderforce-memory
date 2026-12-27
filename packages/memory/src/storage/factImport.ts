/**
 * storage/factImport.ts – Import INTO a scope (M03/M06): source timestamp,
 * sequence, tags, importance, TTL and provenance survive; `importedFrom` is
 * stamped onto the provenance; imported facts are `pendingSync` when sync is
 * enabled (new to THIS replica even if another store already had them).
 */

import { WRITE_STORES, bumpOp, deleteRows, putRows, readCounters, writeCounters, type MutationContext } from './factMutations.js';
import { scopedRecordId, type FactStoragePort, type JournalEntry, type MemoryScope, type StoredFactRecord } from './types.js';

export interface ImportResult {
    written: number;
    skipped: number;
}

/**
 * Writes `records` into `scope` in one transaction. 'merge' keeps the record
 * with the newer source timestamp; 'overwrite' always writes. Returns the
 * counts plus the store revision after the import (0 when nothing was written).
 */
export async function importInto(
    storage: FactStoragePort,
    ctx: MutationContext,
    scope: MemoryScope | undefined,
    records: StoredFactRecord[],
    strategy: 'merge' | 'overwrite',
    importedFrom?: string,
): Promise<ImportResult & { revision: number }> {
    return storage.transact(WRITE_STORES, 'readwrite', async (tx) => {
        let counters = await readCounters(tx);
        let written = 0;
        let skipped = 0;
        // Each chunk sees the transaction's previous writes. Within the chunk,
        // update the timestamp immediately so duplicate keys obey input order.
        const chunkSize = strategy === 'overwrite' ? 256 : tx.putMany ? 64 : 1;
        for (let start = 0; start < records.length; start += chunkSize) {
            const chunk = records.slice(start, start + chunkSize);
            const ids = chunk.map(row => scopedRecordId(scope, row.key));
            const times = new Map<string, number>();
            if (strategy === 'merge') {
                const unique = [...new Set(ids)];
                const existing = await Promise.all(unique.map(id => tx.get<StoredFactRecord>('facts', id)));
                existing.forEach((row, i) => { if (row) times.set(unique[i]!, row.timestamp); });
            }
            const pending: StoredFactRecord[] = [];
            for (const [index, incoming] of chunk.entries()) {
                const id = ids[index]!;
                const timestamp = times.get(id);
                if (timestamp !== undefined && timestamp >= incoming.timestamp) {
                    skipped++;
                    continue;
                }
                if (strategy === 'merge') times.set(id, incoming.timestamp);
                const bumped = bumpOp(counters, ctx);
                counters = { ...bumped.counters, seq: Math.max(counters.seq + 1, incoming.seq ?? 0) };
                const record: StoredFactRecord = {
                    ...incoming,
                    id,
                    key         : incoming.key,
                    scope       : { ...(scope ?? {}) },
                    seq         : incoming.seq ?? counters.seq,
                    revision    : counters.revision,
                    opId        : bumped.opId,
                    provenance  : {
                        ...incoming.provenance,
                        ...(importedFrom ? { importedFrom } : {}),
                        originalTimestamp: incoming.provenance?.originalTimestamp ?? incoming.timestamp,
                    },
                    pendingSync : ctx.syncEnabled,
                };
                pending.push(record);
            }
            if (!pending.length) continue;
            written += pending.length;
            await putRows(tx, 'facts', pending);
            await deleteRows(tx, 'tombstones', pending.map(row => row.id));
            if (ctx.syncEnabled) {
                const ops = pending.map(({ opId, id, key, scope, revision, timestamp }): JournalEntry => ({
                    opId, kind: 'remember', id, key, scope, revision, timestamp, synced: false,
                }));
                await putRows(tx, 'journal', ops);
            }
        }
        if (written > 0) await writeCounters(tx, counters);
        return { written, skipped, revision: written > 0 ? counters.revision : 0 };
    });
}
