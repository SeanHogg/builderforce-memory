/**
 * src/contract/regression.extractRePut.test.ts — the re-put skip of `putExtracted` and the claim check of `ExtractRefs.put` ran
 * canonicalJson over the whole (large) extracted array on every re-put. They now compare entry by entry, identity first, with
 * canonicalJson only for an entry that is a different object. The behaviour is unchanged; each test pins one invariant of it.
 */

import type { Extracted } from '../knowledge/model.js';
import { ExtractRefs } from '../knowledge/stores/extractRefs.js';
import { LocalSnapshotStore, type RowChange, type RowPersistence, type SnapshotPersistence } from '../knowledge/stores/localSnapshotStore.js';
import { memPersistence } from '../knowledge/testkit.test-util.js';

const entry = (sourceRef: string, hash: string, keys: string[] = []): Extracted =>
    ({ sourceRef, sourceHash: hash, nodes: [], edges: [], keys }) as unknown as Extracted;
const hashOf = (i: number) => `${i}`.padStart(64, '0');
const A = 'src:r::a.ts';
const B = 'src:r::b.ts';

/** A snapshot persistence that counts its writes. */
function countingPersistence(): SnapshotPersistence & { writes: number } {
    const inner = memPersistence();
    const p: SnapshotPersistence & { writes: number } = {
        writes: 0,
        read: () => inner.read(),
        async write(s: string) { p.writes += 1; await inner.write(s); },
    };
    return p;
}

/** A map-backed row host that records every apply. */
function rowHost(): RowPersistence & { applies: RowChange[] } {
    const db = new Map<string, Extracted[]>();
    const applies: RowChange[] = [];
    return {
        applies,
        async load() { return undefined; },
        async apply(change) {
            applies.push(change);
            for (const [h, e] of change.upserts.extracted) db.set(h, e);
            for (const h of change.deletes.extracted) db.delete(h);
            return { generation: applies.length };
        },
        async loadExtracted(h) { return db.get(h); },
        async loadAllExtracted() { return Object.fromEntries(db); },
    };
}

/** a at H1 (with b), then a moves to H2: H1 is now only a's previous body (`held`), still b's current one. */
async function aMovedAway(store: LocalSnapshotStore, h1Body: Extracted[]): Promise<void> {
    await store.putExtracted(hashOf(1), h1Body);
    await store.putExtracted(hashOf(2), [entry(A, hashOf(2))]);
    expect(await store.hasExtracted(hashOf(1), A)).toBe('held');
}

describe('regression: knowledge store re-put compares entries by identity first', () => {
    it('regression: a re-put of the SAME entry objects is skipped — no claim, no snapshot write', async () => {
        const snap = countingPersistence();
        const store = new LocalSnapshotStore(snap);
        const h1Body = [entry(A, hashOf(1)), entry(B, hashOf(1))];
        await aMovedAway(store, h1Body);
        const writes = snap.writes;
        await store.putExtracted(hashOf(1), h1Body);
        expect(snap.writes).toBe(writes);
        expect(await store.hasExtracted(hashOf(1), A)).toBe('held');
        expect(await store.hasExtracted(hashOf(2), A)).toBe('current');
    });

    it('regression: a re-put of structurally equal COPIES is skipped — no claim, no snapshot write', async () => {
        const snap = countingPersistence();
        const store = new LocalSnapshotStore(snap);
        await aMovedAway(store, [entry(A, hashOf(1)), entry(B, hashOf(1))]);
        const writes = snap.writes;
        await store.putExtracted(hashOf(1), [entry(A, hashOf(1)), entry(B, hashOf(1))]);
        expect(snap.writes).toBe(writes);
        expect(await store.hasExtracted(hashOf(1), A)).toBe('held');
        expect(await store.hasExtracted(hashOf(2), A)).toBe('current');
    });

    it('regression: a skipped re-put applies nothing in row mode (same objects and equal copies)', async () => {
        const rows = rowHost();
        const store = new LocalSnapshotStore(undefined, { rows });
        const h1Body = [entry(A, hashOf(1)), entry(B, hashOf(1))];
        await store.putExtracted(hashOf(1), h1Body);
        const applied = rows.applies.length;
        await store.putExtracted(hashOf(1), h1Body);
        await store.putExtracted(hashOf(1), [entry(A, hashOf(1)), entry(B, hashOf(1))]);
        expect(rows.applies.length).toBe(applied);
    });

    it('regression: a re-put with one CHANGED entry still claims it and is written', async () => {
        const snap = countingPersistence();
        const store = new LocalSnapshotStore(snap);
        const h1Body = [entry(A, hashOf(1)), entry(B, hashOf(1))];
        await aMovedAway(store, h1Body);
        const writes = snap.writes;
        await store.putExtracted(hashOf(1), [entry(A, hashOf(1), ['changed']), h1Body[1]!]);
        expect(snap.writes).toBeGreaterThan(writes);
        expect(await store.hasExtracted(hashOf(1), A)).toBe('current');
        expect(await store.getExtracted(hashOf(1))).toEqual([entry(A, hashOf(1), ['changed']), entry(B, hashOf(1))]);
    });

    it('regression: a re-put with a different entry count is not skipped', async () => {
        const snap = countingPersistence();
        const store = new LocalSnapshotStore(snap);
        const h1Body = [entry(A, hashOf(1))];
        await store.putExtracted(hashOf(1), h1Body);
        const writes = snap.writes;
        await store.putExtracted(hashOf(1), [h1Body[0]!, entry(B, hashOf(1))]);
        expect(snap.writes).toBeGreaterThan(writes);
        expect(await store.hasExtracted(hashOf(1), B)).toBe('current');
    });
});

describe('regression: ExtractRefs.put claim check is identity first', () => {
    it('regression: prior entries that are the identical objects make no claim', () => {
        const refs = new ExtractRefs();
        const h1Body = [entry(A, hashOf(1)), entry(B, hashOf(1))];
        refs.put(hashOf(1), h1Body);
        refs.put(hashOf(2), [entry(A, hashOf(2))]);
        expect(refs.standing(hashOf(1), A)).toBe('held');
        expect(refs.put(hashOf(1), h1Body, h1Body)).toEqual([]);
        expect(refs.standing(hashOf(1), A)).toBe('held');
        expect(refs.standing(hashOf(2), A)).toBe('current');
    });

    it('regression: prior entries that are structurally equal copies make no claim', () => {
        const refs = new ExtractRefs();
        refs.put(hashOf(1), [entry(A, hashOf(1))]);
        refs.put(hashOf(2), [entry(A, hashOf(2))]);
        refs.put(hashOf(1), [entry(A, hashOf(1))], [entry(A, hashOf(1))]);
        expect(refs.standing(hashOf(1), A)).toBe('held');
        expect(refs.standing(hashOf(2), A)).toBe('current');
    });

    it('regression: a changed entry for a sourceRef claims it; the unchanged identical one does not', () => {
        const refs = new ExtractRefs();
        const h1Body = [entry(A, hashOf(1)), entry(B, hashOf(1))];
        refs.put(hashOf(1), h1Body);
        refs.put(hashOf(2), [entry(A, hashOf(2))]);
        refs.put(hashOf(3), [entry(B, hashOf(3))]);
        expect(refs.standing(hashOf(1), A)).toBe('held');
        expect(refs.standing(hashOf(1), B)).toBe('held');
        refs.put(hashOf(1), [entry(A, hashOf(1), ['changed']), h1Body[1]!], h1Body);
        expect(refs.standing(hashOf(1), A)).toBe('current');
        expect(refs.standing(hashOf(2), A)).toBe('held');
        expect(refs.standing(hashOf(1), B)).toBe('held');
        expect(refs.standing(hashOf(3), B)).toBe('current');
    });

    it('regression: an entry with no prior entry for its sourceRef claims it', () => {
        const refs = new ExtractRefs();
        refs.put(hashOf(1), [entry(A, hashOf(1))], [entry(B, hashOf(1))]);
        expect(refs.standing(hashOf(1), A)).toBe('current');
    });
});
