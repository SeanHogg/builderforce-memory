/**
 * tests/vectorstore-dense-index.test.ts — `MemoryVectorStore` on the shared dense index
 * (`retrieval/dense`): behaviour the store gained or must keep after the move.
 */

import { MemoryVectorStore } from '../src/vectorstore/MemoryVectorStore.js';
import type { VectorRecord } from '../src/vectorstore/types.js';

const vec = (x: number, y: number) => Float32Array.from([x, y]);
const rec = (id: string, vector: Float32Array | undefined, metadata: Record<string, unknown> = {}): VectorRecord =>
    ({ id, text: `text ${id}`, metadata: { tenantId: 't', acl: ['*'], ...metadata }, ...(vector ? { vector } : {}) }) as VectorRecord;

describe('MemoryVectorStore on the shared dense index', () => {
    it('regression: a record that loses its vector leaves the dense results', async () => {
        const store = new MemoryVectorStore({ annThreshold: 1 });
        await store.upsert([rec('a', vec(1, 0)), rec('b', vec(0.9, 0.1))]);
        expect((await store.query({ vector: vec(1, 0), topK: 2 })).map((h) => h.id)).toEqual(['a', 'b']);

        await store.upsert([rec('a', undefined)]);
        expect((await store.query({ vector: vec(1, 0), topK: 2 })).map((h) => h.id)).toEqual(['b']);
    });

    it('regression: a filter is applied during the search, so it fills the page at any size', async () => {
        const store = new MemoryVectorStore({ annThreshold: 4 });
        const records = Array.from({ length: 120 }, (_, i) => {
            const angle = (i / 120) * (Math.PI / 2);
            return rec(`r${i}`, vec(Math.cos(angle), Math.sin(angle)), { band: i % 10 === 0 ? 'keep' : 'drop' });
        });
        await store.upsert(records);
        const hits = await store.query({ vector: vec(1, 0), topK: 5, filter: { op: 'eq', field: 'band', value: 'keep' } });
        expect(hits.map((h) => h.id)).toEqual(['r0', 'r10', 'r20', 'r30', 'r40']);
    });

    it('regression: a dense query on a store with no indexed vectors returns nothing', async () => {
        const store = new MemoryVectorStore();
        await store.upsert([rec('a', undefined)]);
        expect(await store.query({ vector: vec(1, 0), topK: 3 })).toEqual([]);
    });

    it('is exact below annThreshold and orders by cosine then id', async () => {
        const store = new MemoryVectorStore({ annThreshold: 100 });
        await store.upsert([rec('z', vec(1, 0)), rec('m', vec(1, 0)), rec('far', vec(0, 1))]);
        const hits = await store.query({ vector: vec(2, 0), topK: 3 });
        expect(hits.map((h) => h.id)).toEqual(['m', 'z', 'far']);
        expect(hits[0]!.score).toBeCloseTo(1, 6);
    });

    it('stays correct across deletes that trigger compaction', async () => {
        const store = new MemoryVectorStore({ annThreshold: 2, rebuildTombstoneRatio: 0.2 });
        await store.upsert(Array.from({ length: 30 }, (_, i) => rec(`r${i}`, vec(1, i / 30))));
        await store.query({ vector: vec(1, 0), topK: 1 });
        await store.delete(Array.from({ length: 15 }, (_, i) => `r${i}`));
        const hits = await store.query({ vector: vec(1, 0), topK: 3 });
        expect(hits.map((h) => h.id)).toEqual(['r15', 'r16', 'r17']);
        expect(store.size).toBe(15);
    });
});
