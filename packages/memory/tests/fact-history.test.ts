/** tests/fact-history.test.ts — superseded versions, their intervals, and point-in-time recall. */

import 'fake-indexeddb/auto';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { MemoryStore, type MemoryStoreOptions } from '../src/memory/MemoryStore.js';
import { nextVersions } from '../src/storage/factHistory.js';
import { NodeFileStorageAdapter } from '../src/storage/nodeFileAdapter.js';
import type { StoredFactRecord } from '../src/storage/types.js';

let db = 0;
const idbStore = async (opts: MemoryStoreOptions = {}) => new MemoryStore({ dbName: `history-${db++}`, historyLimit: 5, ...opts });

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-history-'));
afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));
const fileStore = async () => new MemoryStore({
    historyLimit: 5,
    storage: await NodeFileStorageAdapter.open(path.join(dir, `${db++}.json`), { watchIntervalMs: 0, fs, path }),
});

describe.each([['IndexedDB', idbStore], ['node file', fileStore]])('fact history on %s', (_name, open) => {
    it('keeps what a change supersedes, and answers as of a past time', async () => {
        const store = await open();
        await store.remember('city', 'lives in Paris', { timestamp: 100 });
        await store.remember('city', 'lives in Rome', { timestamp: 200 });
        expect(await store.recallHistory('city')).toEqual([
            { content: 'lives in Paris', validFrom: 100, validTo: 200 },
            { content: 'lives in Rome', validFrom: 200 },
        ]);
        const asOf = async (at: number) => (await store.recallRanked('lives', 5, undefined, { asOf: at })).hits.map((h) => h.entry.content);
        expect(await asOf(99)).toEqual([]);
        expect(await asOf(100)).toEqual(['lives in Paris']);
        expect(await asOf(199)).toEqual(['lives in Paris']);
        expect(await asOf(200)).toEqual(['lives in Rome']);
        store.close();
    });

    it('forget erases the history too', async () => {
        const store = await open();
        await store.remember('token', 'old secret', { timestamp: 100 });
        await store.remember('token', 'redacted', { timestamp: 200 });
        await store.forget('token');
        expect(await store.recallHistory('token')).toEqual([]);
        await store.remember('token', 'new', { timestamp: 300 });
        expect(await store.recallHistory('token')).toEqual([{ content: 'new', validFrom: 300 }]);
        store.close();
    });
});

describe('what counts as a new version', () => {
    it('the same content or a rewrite does not', async () => {
        const store = await idbStore();
        await store.remember('k', 'long body', { timestamp: 100 });
        await store.remember('k', 'long body', { timestamp: 200 });
        await store.remember('k', 'stub', { timestamp: 300, rewrite: true });
        expect(await store.recallHistory('k')).toEqual([{ content: 'stub', validFrom: 100 }]);
        expect((await store.recall('k'))!.timestamp).toBe(300);
    });

    it('records nothing by default, and keeps only the newest versions up to the limit', async () => {
        const off = await idbStore({ historyLimit: undefined });
        const two = await idbStore({ historyLimit: 2 });
        for (const store of [off, two]) {
            for (let i = 1; i <= 4; i++) await store.remember('k', `v${i}`, { timestamp: i });
        }
        expect((await off.recallHistory('k')).map((v) => v.content)).toEqual(['v4']);
        expect((await two.recallHistory('k')).map((v) => v.content)).toEqual(['v2', 'v3', 'v4']);
    });

    it('a store without a limit leaves history that is already there', () => {
        const history = [{ content: 'a', validFrom: 1, validTo: 2 }];
        const existing = { content: 'b', timestamp: 2, validFrom: 2, history } as StoredFactRecord;
        expect(nextVersions(existing, 'c', 3)).toEqual({ validFrom: 3, history });
    });

    it('a replay with limit 0 stores no history', () => {
        const replay = { validFrom: 5, history: [{ content: 'a', validFrom: 1, validTo: 5 }] };
        expect(nextVersions(undefined, 'b', 9, { limit: 0, replay })).toEqual({ validFrom: 5, history: undefined });
        expect(nextVersions(undefined, 'b', 9, { limit: 1, replay })).toEqual(replay);
    });
});

describe('version intervals', () => {
    it('a backdated write gives the old version an empty interval, not a negative one', async () => {
        const store = await idbStore();
        await store.remember('k', 'newer', { timestamp: 200 });
        await store.remember('k', 'backdated', { timestamp: 100 });
        expect((await store.recallHistory('k'))[0]).toEqual({ content: 'newer', validFrom: 200, validTo: 200 });
    });

    it('a version ends when its TTL ran out', async () => {
        const store = await idbStore();
        await store.remember('k', 'short-lived', { timestamp: 100, ttlMs: 50 });
        await store.remember('k', 'next', { timestamp: 500 });
        expect((await store.recallHistory('k'))[0]).toEqual({ content: 'short-lived', validFrom: 100, validTo: 150 });
        expect((await store.recallRanked('short lived next', 5, undefined, { asOf: 300 })).hits).toEqual([]);
    });

    it('an expired or absent fact has no history', async () => {
        const store = await idbStore();
        await store.remember('k', 'gone', { timestamp: 100, ttlMs: 1 });
        expect(await store.recallHistory('k')).toEqual([]);
        expect(await store.recallHistory('never')).toEqual([]);
    });
});

it('export and import carry the versions, cut to the limit of the target', async () => {
    const source = await idbStore();
    for (let i = 1; i <= 3; i++) await source.remember('k', `v${i}`, { timestamp: i });
    const entries = await source.exportAll();
    const [same, one, none] = await Promise.all([idbStore(), idbStore({ historyLimit: 1 }), idbStore({ historyLimit: 0 })]);
    await Promise.all([same, one, none].map((store) => store.importAll(entries, 'overwrite')));
    expect(await same.recallHistory('k')).toEqual(await source.recallHistory('k'));
    expect((await one.recallHistory('k')).map((v) => v.content)).toEqual(['v2', 'v3']);
    expect((await none.recallHistory('k')).map((v) => v.content)).toEqual(['v3']);
});
