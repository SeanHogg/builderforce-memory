/**
 * knowledge/stores/snapshotPorts.ts — the persistence ports and options of a {@link LocalSnapshotStore}. Moved out of
 * localSnapshotStore.ts (which re-exports them) so the store stays one class.
 */

import type { RowPersistence } from './rowDelta.js';

export interface SnapshotPersistence {
    read(): Promise<string | undefined>;
    write(snapshot: string): Promise<void>;
    /** Keeps the bytes of a snapshot that did not parse (e.g. as `<snapshot>.corrupt`) before the store starts empty. Optional: without it they are lost. */
    keepAside?(text: string): Promise<void>;
}

/**
 * Append-only, content-addressed home of the extract cache (PRD 41 A10 rule 7). JSON Lines, one
 * `{"h":"<hash>","e":[...]}` per line; the LAST line for a hash wins, an unparseable (torn) line is ignored.
 */
export interface ExtractedLogPersistence {
    read(): Promise<string | undefined>;
    /** Appends `text` (whole lines, newline-terminated) to the end of the log. */
    append(text: string): Promise<void>;
    /** Replaces the whole log with `text` (atomically where the host can). Optional: without it the log is never compacted. */
    replace?(text: string): Promise<void>;
}

export interface LocalSnapshotStoreOptions {
    /** When given, the extract cache lives in this log and the snapshot omits `extracted`. Ignored with `rows`. */
    extractedLog?: ExtractedLogPersistence;
    /** Row-level persistence (a SQLite file): only changed rows are written; `SnapshotPersistence` and `extractedLog` are not used. */
    rows?: RowPersistence;
    /** ISO clock for `staleAt`. Default `new Date().toISOString()`. */
    now?(): string;
    /**
     * Inside `batched`, a mutation persists when this many ms passed since the last write (a crash loses at most this much).
     * Default 30_000. In row mode it also persists (awaited) once the pending delta reaches `ROW_APPLY_CAP` rows.
     */
    checkpointMs?: number;
    /** Millisecond clock for the checkpoint. Default `Date.now`. */
    nowMs?(): number;
    /**
     * Told about a failure the store recovers from on its own, so it is never silent: a checkpoint or row-cap apply inside
     * `batched` that failed (the rows stay pending and the batch end or flush writes them, throwing if that fails too), and an
     * extract-log compaction that failed at load (the log stays uncompacted), and in row mode a `changedElsewhere` check or its
     * reload that failed (the read answers from memory; the next read checks again). Must not throw.
     */
    onError?(err: unknown): void;
    /**
     * Row mode: a read checks `changedElsewhere` (and reloads the whole store when it is true) at most once per this many ms; a read
     * inside the window answers from memory. Default 0: every read outside a batch checks. A host whose other windows commit often
     * (a review applies every `ROW_APPLY_CAP` rows) sets it, e.g. to `checkpointMs`, so each commit does not cost every window a reload.
     */
    reloadEveryMs?: number;
}
