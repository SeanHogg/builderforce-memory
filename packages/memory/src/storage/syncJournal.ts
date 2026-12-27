/**
 * storage/syncJournal.ts – The sync-acknowledgement half of the journal (M04/M06).
 *
 * The journal holds only operations still owed to a sync target: entries are
 * written unsynced (and only when sync is enabled — see `factMutations.journal`)
 * and are DELETED once acknowledged, so the journal stays bounded by the
 * outstanding work instead of growing with every write ever made.
 */

import { deleteRows } from './factMutations.js';
import type { StorageTransaction, FactStoragePort, JournalEntry, StoredFactRecord, TombstoneRecord } from './types.js';

/** Journal entries not yet acknowledged by sync — the pending operation set. */
export async function pendingOps(storage: FactStoragePort): Promise<JournalEntry[]> {
    return storage.transact(['journal'], 'readonly', async (tx) => {
        const all = await tx.getAll<JournalEntry>('journal');
        return all.filter((j) => !j.synced);
    });
}

/**
 * Acknowledges synced operations: their journal entries are pruned, and the
 * facts/tombstones they produced clear `pendingSync`, making cap eviction
 * eligible again. Rows already marked synced (written by older versions,
 * which journaled every write even without sync) are pruned too.
 */
export async function markSynced(storage: FactStoragePort, opIds: string[]): Promise<void> {
    if (opIds.length === 0) return;
    const acked = new Set(opIds);
    await storage.transact(['journal', 'facts', 'tombstones'], 'readwrite', async (tx) => {
        const journal = await tx.getAll<JournalEntry>('journal');
        const remove: string[] = [];
        for (const entry of journal) if (entry.synced || acked.has(entry.opId)) remove.push(entry.opId);
        await deleteRows(tx, 'journal', remove);
        await clearPending(tx, 'facts', acked);
        await clearPending(tx, 'tombstones', acked);
    });
}

async function clearPending(tx: StorageTransaction, store: 'facts' | 'tombstones', acked: Set<string>): Promise<void> {
    const rows = await tx.getAll<StoredFactRecord | TombstoneRecord>(store);
    const changed: Array<StoredFactRecord | TombstoneRecord> = [];
    for (const row of rows) {
        if (row.pendingSync && acked.has(row.opId)) changed.push({ ...row, pendingSync: false });
    }
    if (!changed.length) return;
    if (tx.putMany) return tx.putMany(store, changed);
    for (const row of changed) await tx.put(store, row);
}
