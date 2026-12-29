/**
 * memory/records.ts – Mapping between the public {@link MemoryEntry} shape and
 * the durable {@link StoredFactRecord}, plus the TTL and ordering rules every
 * MemoryStore read shares.
 */

import type { RememberRecordInput } from '../storage/ScopedFactRepository.js';
import { newestVersions, validFromOf } from '../storage/factHistory.js';
import type { MemoryScope, StoredFactRecord } from '../storage/types.js';
import type { FactHistoryEntry, MemoryEntry, MemoryStoreOptions, RememberOptions } from './types.js';

/** True once `ttlMs` has elapsed since the entry's (source) timestamp. */
export function isExpired(entry: { timestamp: number; ttlMs?: number }): boolean {
    if (entry.ttlMs == null) return false;
    return Date.now() > entry.timestamp + entry.ttlMs;
}

/**
 * Newest first; same-millisecond ties break by the durable write sequence so
 * ordering is deterministic (and survives restarts).
 */
export function newestFirst(a: StoredFactRecord, b: StoredFactRecord): number {
    return b.timestamp - a.timestamp || b.seq - a.seq;
}

/** Non-expired records, newest first, as public entries. */
export function liveEntries(records: StoredFactRecord[]): MemoryEntry[] {
    return records.filter((r) => !isExpired(r)).sort(newestFirst).map(toEntry);
}

/** Every version of a fact, oldest first; the current one is last and has no `validTo`. */
export function versionsOf(record: StoredFactRecord): FactHistoryEntry[] {
    return [...(record.history ?? []), { content: record.content, validFrom: validFromOf(record) }];
}

/**
 * The live facts as they were at `at`: each with the content that was true then,
 * and without the facts that had none. Tags and importance are the current ones.
 */
export function entriesAsOf(records: StoredFactRecord[], at: number): MemoryEntry[] {
    return records.filter((r) => !isExpired(r)).sort(newestFirst).flatMap((record) => {
        const version = versionsOf(record).filter((v) => v.validFrom <= at && at < (v.validTo ?? Infinity)).at(-1);
        if (!version) return [];
        // The history is dropped: it would describe times after `at`.
        return [{ ...toEntry(record), content: version.content, timestamp: version.validFrom, validFrom: version.validFrom, history: undefined }];
    });
}

export function toEntry(record: StoredFactRecord): MemoryEntry {
    return {
        key        : record.key,
        content    : record.content,
        timestamp  : record.timestamp,
        seq        : record.seq,
        ttlMs      : record.ttlMs,
        type       : record.type,
        tags       : record.tags,
        importance : record.importance,
        revision   : record.revision,
        opId       : record.opId,
        scope      : { ...record.scope },
        provenance : record.provenance,
        pendingSync: record.pendingSync,
        validFrom  : record.validFrom,
        history    : record.history,
    };
}

/** The store-level defaults every write shares. */
export type WriteDefaults = Pick<MemoryStoreOptions, 'defaultTtlMs' | 'historyLimit'>;

/** A `remember` call's options as a repository write (store defaults applied). */
export function rememberInput(content: string, opts: RememberOptions | undefined, defaults: WriteDefaults): RememberRecordInput {
    return {
        content,
        timestamp : opts?.timestamp,
        ttlMs     : opts?.ttlMs ?? defaults.defaultTtlMs,
        type      : opts?.type,
        tags      : opts?.tags,
        importance: opts?.importance,
        provenance: opts?.provenance,
        versioning: { limit: defaults.historyLimit ?? 0, rewrite: opts?.rewrite, replay: opts?.replay },
    };
}

/**
 * An exported entry as an import record for `scope` (id/revision reassigned by the
 * repository). Its history is cut to `historyLimit` when the store sets one.
 */
export function toImportRecord(e: MemoryEntry, scope: MemoryScope, historyLimit?: number): StoredFactRecord {
    return {
        id         : '',
        key        : e.key,
        scope,
        content    : e.content,
        timestamp  : e.timestamp,
        seq        : e.seq ?? 0,
        revision   : 0,
        opId       : e.opId ?? '',
        ttlMs      : e.ttlMs,
        type       : e.type,
        tags       : e.tags,
        importance : e.importance,
        provenance : e.provenance,
        pendingSync: false,
        validFrom  : e.validFrom,
        history    : historyLimit === undefined ? e.history : newestVersions(e.history, historyLimit),
    };
}
