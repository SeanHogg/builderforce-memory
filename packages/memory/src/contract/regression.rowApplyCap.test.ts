/**
 * src/contract/regression.rowApplyCap.test.ts — inside a `batched` run, a row-persisted LocalSnapshotStore applies its pending
 * delta once it holds ROW_APPLY_CAP rows (VSIX extension-host perf gate: one batch-end apply carrying a whole review's delta was a
 * single 150-300 ms SQLite transaction on the host thread). Every apply is still ONE `RowPersistence.apply` (one transaction), a
 * mutation's rows never split across applies, and the review's manifests still follow the store (reviewFinish.ts: the IngestManifest
 * is a separate port, written only after `flush()` made every fact durable; the scope row, with its `lastDigest`, is the store's own
 * stamp and is marked in the same mutation as its facts).
 */

import type { Extracted, NodeRef, ScopeRecord, StoredFact, StoredRelation } from '../knowledge/model.js';
import { LocalSnapshotStore, type LocalSnapshotStoreOptions, type RowChange, type RowPersistence } from '../knowledge/stores/localSnapshotStore.js';
import { ROW_APPLY_CAP } from '../knowledge/stores/rowDelta.js';
import { ROW_APPLY_CAP as PUBLIC_ROW_APPLY_CAP } from '../knowledge/index.js';

const SCOPE: ScopeRecord = { rootId: 'a', title: 'A', packs: ['docs'] };
const fact = (key: string): StoredFact => ({ key, content: `c:${key}`, source: 's', importance: 0.5, origin: 'model', fileAnchors: [] });
const rel = (i: number): StoredRelation => ({ from: `fact:${i}` as NodeRef, to: `src:a::f${i}.md#s` as NodeRef, kind: 'about', weight: 1, origin: 'model', sourceHash: 'h' });
/** One body per source: no put evicts another, so each put marks exactly one row. */
const body = (i: number): Extracted[] => [{ sourceRef: `src:a::f${i}.md` as NodeRef, sourceHash: `h${i}`, nodes: [], edges: [], keys: [] }];

const rowsOf = (c: RowChange): number =>
    c.upserts.scopes.length + c.upserts.facts.length + c.upserts.relations.length + c.upserts.extracted.length + c.upserts.recheck.length
    + c.deletes.scopes.length + c.deletes.facts.length + c.deletes.relations.length + c.deletes.extracted.length + c.deletes.recheck.length;

interface CountingRows extends RowPersistence {
    applies: RowChange[];
    /** Fact keys committed so far (what a reader of the host would see). */
    durableFacts: Set<string>;
    durableBodies: Set<string>;
    failNext: number;
    /** When set, every apply (after being recorded) waits for it. */
    hold?: Promise<void>;
}

/** A fake host: every apply is one "transaction", recorded whole; it can fail the next N applies. */
function countingRows(): CountingRows {
    const r: CountingRows = {
        applies: [], durableFacts: new Set(), durableBodies: new Set(), failNext: 0,
        async load() { return undefined; },
        async apply(change) {
            r.applies.push(change);
            if (r.hold) await r.hold;
            if (r.failNext > 0) { r.failNext -= 1; throw new Error('disk full'); }
            for (const [, f] of change.upserts.facts) r.durableFacts.add(f.key);
            for (const [h] of change.upserts.extracted) r.durableBodies.add(h);
            return { generation: r.applies.length };
        },
    };
    return r;
}

// `nowMs` never moves: no time checkpoint fires, so every apply inside a batch is the cap's.
const capStore = (rows: RowPersistence, extra: Omit<LocalSnapshotStoreOptions, 'rows'> = {}) =>
    new LocalSnapshotStore(undefined, { rows, now: () => 'T', nowMs: () => 0, ...extra });
const settle = async () => { for (let i = 0; i < 5; i++) await new Promise((r) => setImmediate(r)); };

describe('regression: row-persisted batches apply in bounded transactions', () => {
    it('the cap is a named public constant', () => {
        expect(ROW_APPLY_CAP).toBe(512);
        expect(PUBLIC_ROW_APPLY_CAP).toBe(ROW_APPLY_CAP);
    });

    it(`regression: a batch with more than CAP marked rows applies in transactions of at most CAP rows`, async () => {
        const rows = countingRows();
        const store = capStore(rows);
        const n = 3 * ROW_APPLY_CAP + 7;
        let appliesInsideBatch = 0;
        await store.batched(async () => {
            for (let i = 0; i < n; i++) await store.putExtracted(`h${i}`, body(i));
            appliesInsideBatch = rows.applies.length;
        });
        // Three cap-sized applies ran DURING the batch; the batch end carried only the remainder.
        expect(appliesInsideBatch).toBe(3);
        expect(rows.applies.map(rowsOf)).toEqual([ROW_APPLY_CAP, ROW_APPLY_CAP, ROW_APPLY_CAP, 7]);
        for (const c of rows.applies) expect(rowsOf(c)).toBeLessThanOrEqual(ROW_APPLY_CAP);
        expect(rows.durableBodies.size).toBe(n);
    });

    it('regression: a batch under the cap still applies once, at its end', async () => {
        const rows = countingRows();
        const store = capStore(rows);
        await store.batched(async () => {
            for (let i = 0; i < ROW_APPLY_CAP - 1; i++) await store.putExtracted(`h${i}`, body(i));
            expect(rows.applies).toHaveLength(0);
        });
        expect(rows.applies.map(rowsOf)).toEqual([ROW_APPLY_CAP - 1]);
    });

    it('regression: a failed cap apply backs off (no retry per mutation) and the batch end writes every row', async () => {
        const rows = countingRows();
        rows.failNext = 1;
        const store = capStore(rows);
        const n = ROW_APPLY_CAP + 50;
        await store.batched(async () => {
            for (let i = 0; i < n; i++) await store.putExtracted(`h${i}`, body(i));
            // The one failed attempt, then no retry for the rest of the batch (the clock never passes `checkpointMs`).
            expect(rows.applies).toHaveLength(1);
        });
        expect(rows.applies).toHaveLength(2);
        expect(rows.durableBodies.size).toBe(n);
    });

    it('regression: the mutation that crosses the cap waits for its apply (awaited, not a background checkpoint)', async () => {
        const rows = countingRows();
        const store = capStore(rows);
        let release!: () => void;
        await store.batched(async () => {
            for (let i = 0; i < ROW_APPLY_CAP - 1; i++) await store.putExtracted(`h${i}`, body(i));
            rows.hold = new Promise<void>((r) => { release = r; });
            let crossed = false;
            const crossing = store.putExtracted(`h${ROW_APPLY_CAP - 1}`, body(ROW_APPLY_CAP - 1)).then(() => { crossed = true; });
            await settle();
            expect(rows.applies).toHaveLength(1); // the apply started...
            expect(crossed).toBe(false); // ...and the put that crossed the cap is still waiting on it
            rows.hold = undefined;
            release();
            await crossing;
            expect(crossed).toBe(true);
            expect(rows.durableBodies.size).toBe(ROW_APPLY_CAP);
        });
    });

    it('regression: a failed cap apply calls onError with the error, even when the batch-end retry succeeds', async () => {
        const rows = countingRows();
        rows.failNext = 1;
        const errors: unknown[] = [];
        const store = capStore(rows, { onError: (err) => { errors.push(err); } });
        await store.batched(async () => {
            for (let i = 0; i < ROW_APPLY_CAP + 5; i++) await store.putExtracted(`h${i}`, body(i));
        });
        expect(errors).toHaveLength(1);
        expect((errors[0] as Error).message).toBe('disk full');
        expect(rows.durableBodies.size).toBe(ROW_APPLY_CAP + 5);
    });

    it('regression: with checkpointMs = Infinity, a successful apply ends the back-off of a failed cap apply', async () => {
        const rows = countingRows();
        rows.failNext = 1;
        const store = capStore(rows, { checkpointMs: Number.POSITIVE_INFINITY, onError: () => undefined });
        await store.batched(async (flush) => {
            for (let i = 0; i < ROW_APPLY_CAP; i++) await store.putExtracted(`h${i}`, body(i));
            expect(rows.applies).toHaveLength(1); // failed: backing off (forever, with an infinite checkpointMs)
            await flush(); // succeeds: the back-off ends
            expect(rows.applies).toHaveLength(2);
            for (let i = ROW_APPLY_CAP; i < 2 * ROW_APPLY_CAP; i++) await store.putExtracted(`h${i}`, body(i));
            expect(rows.applies).toHaveLength(3); // the cap applies again inside the batch
        });
        expect(rows.applies.map(rowsOf)).toEqual([ROW_APPLY_CAP, ROW_APPLY_CAP, ROW_APPLY_CAP]);
        expect(rows.durableBodies.size).toBe(2 * ROW_APPLY_CAP);
    });

    it('regression: outside a batch every mutation still persists on its own', async () => {
        const rows = countingRows();
        const store = capStore(rows);
        await store.putExtracted('h0', body(0));
        await store.putExtracted('h1', body(1));
        expect(rows.applies.map(rowsOf)).toEqual([1, 1]);
    });
});

describe('contract: manifest entries commit in the apply that carries their facts', () => {
    it('contract: a write past the cap commits its scope row (the digest stamp), facts and relations in ONE apply', async () => {
        const rows = countingRows();
        const store = capStore(rows);
        const many = ROW_APPLY_CAP + 10;
        await store.batched(async () => {
            // Pending rows just under the cap, so the write below is the mutation that crosses it.
            for (let i = 0; i < ROW_APPLY_CAP - 3; i++) await store.putExtracted(`h${i}`, body(i));
            await store.write({
                scope: { ...SCOPE, lastDigest: 'd1' },
                facts: Array.from({ length: many }, (_, i) => fact(`claim:k${i}`)),
                relations: Array.from({ length: 5 }, (_, i) => rel(i)),
            });
        });
        const withScope = rows.applies.filter((c) => c.upserts.scopes.length > 0);
        expect(withScope).toHaveLength(1);
        const carrier = withScope[0]!;
        expect(carrier.upserts.scopes[0]!.lastDigest).toBe('d1');
        expect(carrier.upserts.facts).toHaveLength(many);
        expect(carrier.upserts.relations).toHaveLength(5);
        // No other apply carries any of that write's rows.
        for (const c of rows.applies) if (c !== carrier) { expect(c.upserts.facts).toHaveLength(0); expect(c.upserts.relations).toHaveLength(0); }
        // The crossing mutation is never split: that apply exceeds the cap by exactly its own rows.
        expect(rowsOf(carrier)).toBe(ROW_APPLY_CAP - 3 + 1 + many + 5);
    });

    it('contract: when the manifest is written after flush (reviewFinish.ts), every fact of the run is already durable', async () => {
        const rows = countingRows();
        const store = capStore(rows);
        const written: string[] = [];
        let durableAtManifest = new Set<string>();
        await store.batched(async (flush) => {
            for (let i = 0; i < 4 * ROW_APPLY_CAP; i++) {
                await store.putExtracted(`h${i}`, body(i));
                if (i % 97 === 0) {
                    const key = `claim:k${i}`;
                    written.push(key);
                    await store.write({ scope: SCOPE, facts: [fact(key)], relations: [] });
                }
            }
            await flush();
            // The manifest write point: a reader of the host sees every fact the run stored.
            durableAtManifest = new Set(rows.durableFacts);
            await store.write({ scope: { ...SCOPE, lastDigest: 'd2' }, facts: [], relations: [] });
        });
        expect(written.length).toBeGreaterThan(0);
        for (const key of written) expect(durableAtManifest.has(key)).toBe(true);
        // The trailing digest stamp is the batch end's apply: it follows every fact.
        const last = rows.applies[rows.applies.length - 1]!;
        expect(last.upserts.scopes.map((s) => s.lastDigest)).toEqual(['d2']);
    });
});
