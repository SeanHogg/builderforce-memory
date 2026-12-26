/**
 * tests/knowledge-index.cooperative.test.ts — a large index on a host's own thread (Builderforce OWN-G042): compaction and
 * search pause by the budget with the same bytes and hits, vectors are not held twice, an index stored with the earlier
 * `exactBelow` takes the current one, and pair blocking covers a large index.
 */

import type { CooperativeBudget } from '../src/knowledge/cooperative.js';
import { createKnowledgeIndex, loadKnowledgeIndex, loadKnowledgeIndexCooperative, DEFAULT_INDEX_PARAMS, type IndexParams } from '../src/retrieval/knowledge-index/index.js';
import { EMBED_BATCH, EmbeddingCache } from '../src/retrieval/knowledge-index/embeddings.js';
import { exactPairCandidates, PAIR_BLOCK_GROWS_FROM } from '../src/retrieval/knowledge-index/scan.js';
import { buildIndex, makeDocs, makeEmbedder, makeQueries, rng } from './knowledge-index.fixture.js';

/** Due at every look; `onPause` runs in each pause. */
function always(onPause: () => void = () => undefined): CooperativeBudget & { pauses: number } {
    const budget = { pauses: 0, due: () => true, pause: async () => { budget.pauses++; onPause(); } };
    return budget;
}

describe('compact with a budget', () => {
    it.each<[string, Partial<IndexParams>, number]>([
        ['exact mode', {}, 2],
        ['graph mode', { m: 8, efConstruction: 48, exactBelow: 0 }, 4],
    ])('regression: %s pauses at least once a card in every step, with the same bytes', async (_, params, steps) => {
        const docs = makeDocs(150);
        const plain = await buildIndex(docs, makeEmbedder(16), params);
        const stored = createKnowledgeIndex({ params });
        await stored.upsert(docs);
        const next = loadKnowledgeIndex(stored.serialize(), makeEmbedder(16));
        const budget = always();
        await next.compact(budget);
        expect(budget.pauses).toBeGreaterThanOrEqual(steps * docs.length);
        expect(next.digest()).toBe(plain.digest());
        expect(next.serialize()).toEqual(plain.serialize());
    });

    it('regression: publishes the snapshot whole, at the end', async () => {
        const stored = createKnowledgeIndex();
        await stored.upsert(makeDocs(40));
        const index = loadKnowledgeIndex(stored.serialize(), makeEmbedder(16));
        const seen = new Set<number>();
        await index.compact(always(() => seen.add(index.storage().nodes)));
        expect([...seen]).toEqual([0]);
        expect(index.storage().nodes).toBe(40);
    });
});

describe('bulk vectors', () => {
    const items = (n: number) => Array.from({ length: n }, (_, i) => ({ hash: `h${i}`, text: `t${i}` }));

    it('regression: a bulk read hands back the embedder\'s own unit vectors, a plain one copies', async () => {
        const own = new Map<string, Float32Array>();
        const embedder = {
            fingerprint: 'own', dims: 2,
            embed: async (texts: string[]) => texts.map((t) => { const v = Float32Array.of(1, 0); own.set(t, v); return v; }),
        };
        const bulk = await new EmbeddingCache(embedder).vectors(items(3), {});
        expect(bulk.every((v, i) => v === own.get(`t${i}`))).toBe(true);
        const plain = await new EmbeddingCache(embedder).vectors(items(3));
        expect(plain.some((v, i) => v === own.get(`t${i}`))).toBe(false);
        expect(plain).toEqual(bulk);
    });

    it('asks for every batch before it refuses a short answer, which a host collecting texts relies on', async () => {
        const asked: number[] = [];
        const cache = new EmbeddingCache({ fingerprint: 'none', dims: 2, embed: async (texts) => { asked.push(texts.length); return []; } });
        await expect(cache.vectors(items(2 * EMBED_BATCH + 5), {})).rejects.toThrow(/fewer vectors than texts/);
        expect(asked).toEqual([EMBED_BATCH, EMBED_BATCH, 5]);
    });
});

describe('search with a budget', () => {
    it('regression: pauses in the scan and the term building, with the same hits', async () => {
        const docs = makeDocs(300);
        const bytes = (await buildIndex(docs, makeEmbedder(16), {})).serialize();
        const plain = loadKnowledgeIndex(bytes, makeEmbedder(16));
        const paused = loadKnowledgeIndex(bytes, makeEmbedder(16));
        for (const [i, q] of makeQueries(5).entries()) {
            const budget = always();
            expect(await paused.search(q, { k: 10, budget })).toEqual(await plain.search(q, { k: 10 }));
            // The first search builds the terms of every card; later ones only scan.
            expect(budget.pauses).toBeGreaterThanOrEqual(i === 0 ? docs.length : 1);
        }
    });

    it('regression: a card removed while the scan pauses is no hit', async () => {
        const docs = makeDocs(200);
        const index = await buildIndex(docs, makeEmbedder(16), {});
        const q = makeQueries(1)[0]!;
        const [best] = await index.search(q, { k: 1, tiers: ['dense'] });
        const hits = await index.search(q, { k: 200, tiers: ['dense'], budget: always(() => index.remove([best!.id])) });
        expect(hits).toHaveLength(199);
        expect(hits.map((h) => h.id)).not.toContain(best!.id);
    });
});

describe('whole-state reads with a budget', () => {
    it.each<[string, Partial<IndexParams>]>([['exact', {}], ['graph', { m: 8, efConstruction: 48, exactBelow: 0 }]])(
        'regression: %s mode loads, digests and serializes in pauses, with the same outcome', async (_, params) => {
            const docs = makeDocs(120);
            const bytes = (await buildIndex(docs, makeEmbedder(16), params)).serialize();
            const loading = always();
            const index = await loadKnowledgeIndexCooperative(bytes, makeEmbedder(16), loading);
            expect(loading.pauses).toBeGreaterThanOrEqual(3 * docs.length);
            const digesting = always();
            expect(await index.digestCooperative(digesting)).toBe(loadKnowledgeIndex(bytes).digest());
            expect(digesting.pauses).toBeGreaterThanOrEqual(2 * docs.length);
            const serializing = always();
            expect(await index.serializeCooperative(serializing)).toEqual(bytes);
            expect(serializing.pauses).toBeGreaterThanOrEqual(3 * docs.length);
        });

    it('regression: refuses a read the index changed under, instead of handing back a torn one', async () => {
        const index = await buildIndex(makeDocs(50), makeEmbedder(16), {});
        let left = 10;
        const removing = () => always(() => { if (--left === 0) index.remove([index.ids()[0]!]); });
        await expect(index.serializeCooperative(removing())).rejects.toThrow(/changed while/);
        left = 10;
        await expect(index.digestCooperative(removing())).rejects.toThrow(/changed while/);
        expect(index.digest()).toBe(loadKnowledgeIndex(index.serialize()).digest());
    });
});

describe('an index stored with the earlier exactBelow', () => {
    const digestOf = async (params: Partial<IndexParams>): Promise<string> => {
        const index = createKnowledgeIndex({ params });
        await index.upsert(makeDocs(20));
        const loaded = loadKnowledgeIndex(index.serialize(), makeEmbedder(16));
        expect(loaded.digest()).toBe(index.digest());
        await loaded.compact();
        return loaded.digest();
    };

    it('regression: keeps it until its next compaction, then takes the current default; another value is the caller\'s own', async () => {
        const current = await digestOf({});
        expect(DEFAULT_INDEX_PARAMS.exactBelow).toBeGreaterThan(80_000);
        expect(await digestOf({ exactBelow: 20_000 })).toBe(current);
        expect(await digestOf({ exactBelow: 30_000 })).not.toBe(current);
    });
});

describe('pair blocking on a large index', () => {
    it('regression: twins anywhere in the index are candidates, not only those in the first buckets', () => {
        const dims = 160;
        const half = PAIR_BLOCK_GROWS_FROM;
        const r = rng(5);
        const codes = Array.from({ length: 2 * half }, () => Int8Array.from({ length: dims }, () => Math.floor(r() * 255) - 127));
        const twins = Array.from({ length: 40 }, (_, i) => i * 500);
        for (const lo of twins) codes[lo + half] = codes[lo]!.slice();
        const found = new Set(exactPairCandidates(codes, codes.map((_, i) => i), dims).map(([lo, hi]) => `${lo}:${hi}`));
        expect(twins.filter((lo) => !found.has(`${lo}:${lo + half}`))).toEqual([]);
        expect(found.size).toBeLessThanOrEqual(8 * codes.length);
    }, 30_000);
});
