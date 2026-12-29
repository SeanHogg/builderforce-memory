/**
 * storage/factHistory.ts – How a fact's superseded versions are kept.
 *
 * Versions live on the fact's own record, so they commit in the same transaction
 * as the write that supersedes them and need no schema change. Pure.
 */

import type { FactVersion, StoredFactRecord } from './types.js';

/** How one write treats the fact's history. */
export interface FactVersioning {
    /** Superseded versions kept per fact, newest first to stay. 0 records none. */
    limit: number;
    /** The same fact with a new body (compaction): the old body is not a version. */
    rewrite?: boolean;
    /** Restore these values instead of deriving them (snapshot hydration). */
    replay?: { validFrom?: number; history?: FactVersion[] };
}

/** When the record's current content became true (its write time on records without versioning). */
export function validFromOf(record: { validFrom?: number; timestamp: number }): number {
    return record.validFrom ?? record.timestamp;
}

/** The newest `limit` versions of an oldest-first list; undefined when none remain. */
export function newestVersions(history: FactVersion[] | undefined, limit: number): FactVersion[] | undefined {
    // Not `slice(-limit)`: slice(-0) returns everything.
    if (!history?.length || limit <= 0) return undefined;
    return history.slice(Math.max(0, history.length - limit));
}

/** The version `existing` becomes when it is superseded at `timestamp`; its interval is never negative. */
function closedVersion(existing: StoredFactRecord, timestamp: number): FactVersion {
    const validFrom = validFromOf(existing);
    const expiry = existing.ttlMs == null ? Infinity : existing.timestamp + existing.ttlMs;
    return { content: existing.content, validFrom, validTo: Math.max(validFrom, Math.min(timestamp, expiry)) };
}

/** The version fields of the record that replaces `existing` with `content` at `timestamp`. */
export function nextVersions(
    existing: StoredFactRecord | undefined,
    content: string,
    timestamp: number,
    versioning?: FactVersioning,
): Pick<StoredFactRecord, 'validFrom' | 'history'> {
    const limit = versioning?.limit ?? 0;
    const replay = versioning?.replay;
    if (replay) return { validFrom: replay.validFrom ?? timestamp, history: newestVersions(replay.history, limit) };
    if (!existing) return { validFrom: timestamp };
    if (versioning?.rewrite || existing.content === content) {
        return { validFrom: validFromOf(existing), history: existing.history };
    }
    return {
        validFrom: timestamp,
        history: limit > 0
            ? newestVersions([...(existing.history ?? []), closedVersion(existing, timestamp)], limit)
            : existing.history,
    };
}
