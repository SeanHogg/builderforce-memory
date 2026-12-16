/**
 * src/contract/regression.storeOnErrorAndReload.test.ts — two LocalSnapshotStore behaviours that came with the row cap:
 *   - `onError`: a failure the store recovers from on its own is REPORTED, never swallowed (a failed checkpoint or cap apply
 *     inside `batched`, a failed extract-log compaction at load).
 *   - `reloadEveryMs`: another window committing every ROW_APPLY_CAP rows must not cost this window a whole-store reload per
 *     commit; a read checks `changedElsewhere` (and reloads) at most once per window. An apply's own `reloaded` still installs.
 */

import { jest } from '@jest/globals';
import type { Extracted, ScopeRecord, StoredFact } from '../knowledge/model.js';
import {
    LocalSnapshotStore, type ExtractedLogPersistence, type KnowledgeSnapshot, type RowPersistence, type SnapshotPersistence,
} from '../knowledge/stores/localSnapshotStore.js';
import { ROW_APPLY_CAP } from '../knowledge/stores/rowDelta.js';

const SCOPE: ScopeRecord = { rootId: 'a', title: 'A', packs: ['docs'] };
const fact = (key: string): StoredFact => ({ key, content: `c:${key}`, source: 's', importance: 0.5, origin: 'model', fileAnchors: [] });
const ex = (n: string) => [{ name: n }] as unknown as Extracted[];
const snapshot = (facts: Record<string, StoredFact[]> = {}): KnowledgeSnapshot => ({ version: 1, scopes: [], facts, relations: {} }) as KnowledgeSnapshot;

describe('regression: LocalSnapshotStore reports the failures it recovers from (onError)', () => {
    it('regression: a failed extract-log compaction at load reaches onError, and the load still succeeds', async () => {
        const lines = [1, 2, 3, 4].map((n) => `${JSON.stringify({ h: 'a', e: ex(`v${n}`) })}\n`);
        const failure = new Error('replace failed');
        const log: ExtractedLogPersistence = {
            async read() { return lines.join(''); },
            async append() { /* nothing appended in this test */ },
            async replace() { throw failure; },
        };
        const snap: SnapshotPersistence = { async read() { return undefined; }, async write() { /* not written in this test */ } };
        const errors: unknown[] = [];
        const store = new LocalSnapshotStore(snap, { extractedLog: log, onError: (err) => { errors.push(err); } });
        expect(await store.getExtracted('a')).toEqual(ex('v4'));
        expect(errors).toEqual([failure]);
    });

    it('regression: a changedElsewhere check that throws reaches onError, and the read still answers from memory', async () => {
        const failure = new Error('data_version failed');
        let loads = 0;
        const rows: RowPersistence = {
            async load() { loads += 1; return snapshot({ b: [fact('claim:held')] }); },
            async apply() { return { generation: 1 }; },
            async changedElsewhere() { throw failure; },
        };
        const errors: unknown[] = [];
        const store = new LocalSnapshotStore(undefined, { rows, onError: (err) => { errors.push(err); } });
        expect((await store.facts({ rootId: 'b' })).map((f) => f.key)).toEqual(['claim:held']);
        expect(errors).toEqual([failure]);
        expect(loads).toBe(1); // the first load only: the failed check reloaded nothing
        // The skip is kept: the next read checks again (and reports again), still answering from memory.
        expect((await store.facts({ rootId: 'b' })).map((f) => f.key)).toEqual(['claim:held']);
        expect(errors).toEqual([failure, failure]);
    });
});

/** Row host whose next `failNext` applies throw. */
function failingRows(): RowPersistence & { failNext: number; applies: number } {
    const r = {
        failNext: 0, applies: 0,
        async load() { return undefined; },
        async apply() {
            r.applies += 1;
            if (r.failNext > 0) { r.failNext -= 1; throw new Error('disk full'); }
            return { generation: r.applies };
        },
    };
    return r;
}

const body = (i: number): Extracted[] => [{ sourceRef: `src:a::f${i}.md`, sourceHash: `h${i}`, nodes: [], edges: [], keys: [] }] as unknown as Extracted[];
const settle = async () => { for (let i = 0; i < 5; i++) await new Promise((r) => setImmediate(r)); };

describe('regression: an onError that throws never breaks the store', () => {
    let unhandled: unknown[];
    const onUnhandled = (reason: unknown) => { unhandled.push(reason); };
    beforeEach(() => {
        unhandled = [];
        process.on('unhandledRejection', onUnhandled);
    });
    afterEach(() => {
        process.off('unhandledRejection', onUnhandled);
        jest.restoreAllMocks();
    });
    const spyConsoleError = () => jest.spyOn(console, 'error').mockImplementation(() => undefined);
    const throwingOnError = () => { throw new Error('onError threw'); };

    it('regression: an onError that throws during a background checkpoint causes no unhandled rejection (its throw is logged)', async () => {
        const logged = spyConsoleError();
        const rows = failingRows();
        rows.failNext = 1;
        let clock = 0;
        const store = new LocalSnapshotStore(undefined, { rows, nowMs: () => clock, checkpointMs: 10, onError: throwingOnError });
        await store.batched(async () => {
            clock = 20; // past checkpointMs: the next mutation starts a BACKGROUND checkpoint
            await store.putExtracted('h0', body(0));
            await settle();
            expect(rows.applies).toBe(1); // the background checkpoint ran and failed
        });
        await settle();
        expect(unhandled).toEqual([]);
        expect(logged).toHaveBeenCalledWith('builderforce-memory: onError threw', expect.any(Error));
        expect(rows.applies).toBe(2); // the batch end wrote it
    });

    it('regression: an onError that throws during a cap apply still lets the crossing mutation resolve', async () => {
        const logged = spyConsoleError();
        const rows = failingRows();
        rows.failNext = 1;
        const store = new LocalSnapshotStore(undefined, { rows, nowMs: () => 0, onError: throwingOnError });
        await store.batched(async () => {
            for (let i = 0; i < ROW_APPLY_CAP; i++) await store.putExtracted(`h${i}`, body(i)); // the last one crosses the cap: awaited apply fails
            expect(rows.applies).toBe(1);
        });
        await settle();
        expect(unhandled).toEqual([]);
        expect(logged).toHaveBeenCalledTimes(1);
        expect(rows.applies).toBe(2);
    });
});

interface ReloadRows extends RowPersistence {
    loads: number;
    checks: number;
    /** Facts another window committed (root 'b'). */
    theirs: StoredFact[];
    /** Facts this store's applies committed, by root. */
    mine: Record<string, StoredFact[]>;
    /** When set, the next apply answers `reloaded` with every row (read after the change, as the port requires). */
    reloadOnApply: boolean;
}

/** A host where another window commits all the time: `changedElsewhere` is always true. */
function busyRows(): ReloadRows {
    const all = (): KnowledgeSnapshot => snapshot({ ...r.mine, b: [...(r.mine.b ?? []), ...r.theirs] });
    const r: ReloadRows = {
        loads: 0, checks: 0, theirs: [], mine: {}, reloadOnApply: false,
        async load() { r.loads += 1; return all(); },
        async apply(change) {
            for (const [root, f] of change.upserts.facts) (r.mine[root] ??= []).push(f);
            const reload = r.reloadOnApply;
            r.reloadOnApply = false;
            return { generation: 1, ...(reload ? { reloaded: all() } : {}) };
        },
        async changedElsewhere() { r.checks += 1; return true; },
    };
    return r;
}

describe('regression: a row store reloads after another window commits at most once per reloadEveryMs', () => {
    it('regression: N reads inside one window reload once; the first read after the window reloads again', async () => {
        const rows = busyRows();
        let clock = 0;
        const store = new LocalSnapshotStore(undefined, { rows, nowMs: () => clock, reloadEveryMs: 1000 });
        await store.facts({ rootId: 'b' }); // the first load, then the first check reloads (no reload yet to wait from)
        rows.loads = 0;
        rows.checks = 0;

        clock = 500; // inside the window opened by that reload
        rows.theirs.push(fact('claim:1'));
        for (let i = 0; i < 5; i++) expect(await store.facts({ rootId: 'b' })).toEqual([]); // answered from memory
        expect(rows.loads).toBe(0);
        expect(rows.checks).toBe(0); // not even checked: the host's changed state is not consumed

        clock = 1500; // past the window
        for (let i = 0; i < 5; i++) expect((await store.facts({ rootId: 'b' })).map((f) => f.key)).toEqual(['claim:1']);
        expect(rows.loads).toBe(1);

        clock = 2600;
        await store.facts({ rootId: 'b' });
        expect(rows.loads).toBe(2);
    });

    it('regression: without reloadEveryMs every read still checks and reloads (unchanged default)', async () => {
        const rows = busyRows();
        const store = new LocalSnapshotStore(undefined, { rows, nowMs: () => 0 });
        await store.facts({ rootId: 'b' });
        rows.loads = 0;
        for (let i = 0; i < 3; i++) await store.facts({ rootId: 'b' });
        expect(rows.loads).toBe(3);
    });

    it('regression: an apply\'s own `reloaded` still installs inside the window', async () => {
        const rows = busyRows();
        const store = new LocalSnapshotStore(undefined, { rows, nowMs: () => 0, reloadEveryMs: Number.POSITIVE_INFINITY });
        await store.facts({ rootId: 'b' });
        rows.theirs.push(fact('claim:theirs'));
        rows.reloadOnApply = true;
        await store.write({ scope: SCOPE, facts: [fact('claim:mine')], relations: [] });
        expect((await store.facts({ rootId: 'b' })).map((f) => f.key)).toEqual(['claim:theirs']);
        expect((await store.facts({ rootId: 'a' })).map((f) => f.key)).toEqual(['claim:mine']);
    });
});
