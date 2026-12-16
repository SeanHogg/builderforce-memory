/**
 * knowledge/stores/persistSchedule.ts — WHEN a {@link LocalSnapshotStore} persists, moved out of the store: the dirty flag, the
 * one-at-a-time persist chain, and inside a `batched` run the checkpoints (every `checkpointMs`, and in row mode an awaited one
 * once the pending delta holds {@link ROW_APPLY_CAP} rows). WHAT is written (the snapshot, the row delta, the extract log) stays
 * with the store, behind {@link PersistHooks}.
 *
 * A failed checkpoint is not lost: the store stays dirty and the batch's end or flush writes (and throws) it. It is REPORTED at
 * once to `onError`, and it backs off by `checkpointMs` so a failing disk is not retried on every mutation.
 */

import { ROW_APPLY_CAP, type RowDelta } from './rowDelta.js';

/** What the store writes; the schedule only decides when. */
export interface PersistHooks {
    /** The store has loaded: nothing is persisted before. */
    ready(): boolean;
    /** Runs on every persist step before the dirty check (the extract log's append). */
    beforeWrite(): Promise<void>;
    /** Writes the snapshot, or applies the row delta. */
    write(): Promise<void>;
}

export interface PersistClock {
    nowMs(): number;
    checkpointMs: number;
}

export class PersistSchedule {
    /** Memory is ahead of what was persisted. */
    dirty = false;
    private persistedAt = 0;
    /** When the last checkpoint failed: the row cap backs off `checkpointMs` from it. Reset by every successful write. */
    private failedAt = Number.NEGATIVE_INFINITY;
    /** Serializes persist steps; never rejects. */
    private persisting: Promise<void> = Promise.resolve();
    /** Steps queued or running on the persist chain. */
    private steps = 0;
    /** A checkpoint in flight (at most one). */
    private checkpointing: Promise<void> | undefined;

    constructor(
        private readonly hooks: PersistHooks,
        private readonly delta: RowDelta | undefined,
        private readonly clock: PersistClock,
        private readonly onError?: (err: unknown) => void,
    ) {}

    /** A step is in flight on the persist chain. */
    get busy(): boolean { return this.steps > 0; }

    /** The outermost batch opened: the checkpoint clock starts now. */
    batchStarted(): void { this.persistedAt = this.clock.nowMs(); }

    /** Runs a step after the previous persist step (one at a time); the chain itself never rejects. */
    chain<T>(step: () => Promise<T>): Promise<T> {
        const run = this.persisting.then(step);
        this.steps += 1;
        this.persisting = run.then(() => undefined, () => undefined).then(() => { this.steps -= 1; });
        return run;
    }

    /**
     * Runs `beforeWrite`, then writes if memory is ahead, one write at a time. It runs OUTSIDE the store's mutation queue: a large
     * write must never hold up reads or the next mutation's in-memory apply (PRD 41 A10). A failed write leaves the store dirty,
     * so the next one retries it.
     */
    persistIfDirty(): Promise<void> {
        return this.chain(async () => {
            if (!this.hooks.ready()) return;
            await this.hooks.beforeWrite();
            if (!this.dirty) return;
            this.dirty = false;
            try {
                await this.hooks.write();
            } catch (err) {
                this.dirty = true;
                throw err;
            }
            this.persistedAt = this.clock.nowMs();
            this.failedAt = Number.NEGATIVE_INFINITY;
        });
    }

    /**
     * Inside a batch: a checkpoint in the BACKGROUND once `checkpointMs` passed, or (row mode) an AWAITED one once the pending
     * delta holds {@link ROW_APPLY_CAP} rows, so a review's delta reaches the host as many bounded transactions, never one huge one
     * at batch end. The cap never splits a mutation: one mutation marks its rows synchronously (a `write`'s scope with its facts and
     * relations, a body with its evictions), and an apply takes the WHOLE pending delta, so they always share one transaction.
     */
    async checkpointIfDue(): Promise<void> {
        const clock = this.clock;
        const overCap = () => (this.delta?.size ?? 0) >= ROW_APPLY_CAP && clock.nowMs() - this.failedAt >= clock.checkpointMs;
        // Over the cap: wait out a checkpoint already in flight, then look again (it may have taken these rows).
        if (overCap()) while (this.checkpointing) await this.checkpointing;
        const capped = overCap();
        if (this.checkpointing || !(capped || clock.nowMs() - this.persistedAt >= clock.checkpointMs)) return;
        const run = this.persistIfDirty()
            .catch((err: unknown) => {
                this.persistedAt = this.failedAt = clock.nowMs();
                this.onError?.(err);
            })
            .finally(() => { this.checkpointing = undefined; });
        this.checkpointing = run;
        if (capped) await run;
    }
}
