/**
 * tests/knowledge-index.interleaved.test.ts — a write, a compaction or a hand-over of terms that lands while a search, a
 * whole-state read or another compaction waits (Builderforce OWN-G042): nothing read after the wait may mix two states.
 */

import type { CooperativeBudget } from '../src/knowledge/cooperative.js';
import { createKnowledgeIndex, loadKnowledgeIndex, type DeterministicKnowledgeIndexType, type EmbedderPort, type IndexParams } from '../src/retrieval/knowledge-index/index.js';
import { buildIndex, makeDocs, makeEmbedder, makeQueries } from './knowledge-index.fixture.js';

const DIMS = 16;
const GRAPH: Partial<IndexParams> = { m: 8, efConstruction: 48, exactBelow: 0 };
const [Q] = makeQueries(1) as [string];
/** Sorts before every fixture card, so a compaction that takes it in moves every node by one. */
const FIRST = { id: 'aaa:first', text: 'zzz unrelated' };

/** Pauses at every look, and runs `work` in the `nth` pause. */
function inPause(nth: number, work: () => unknown): CooperativeBudget {
    let pauses = 0;
    return { due: () => true, pause: async () => { if (++pauses === nth) await work(); } };
}
/** Never due: the call still waits once, for its own promise. */
const unhurried: CooperativeBudget = { due: () => false, pause: async () => undefined };

/** A budget that pauses once, at the `nth` look, until `go()`. */
function heldOnce(nth = 1): CooperativeBudget & { go: () => void } {
    let go!: () => void;
    const held = new Promise<void>((resolve) => { go = resolve; });
    let looks = 0;
    return { due: () => ++looks === nth, pause: () => held, go };
}

/** An embedder that runs `during()` inside its next `embed` of card texts once armed. */
function interruptible(): EmbedderPort & { during?: () => Promise<unknown> } {
    const inner = makeEmbedder(DIMS);
    const port: EmbedderPort & { during?: () => Promise<unknown> } = {
        fingerprint: inner.fingerprint, dims: DIMS,
        embed: async (texts) => {
            const work = texts.includes(Q) ? undefined : port.during;
            if (work) {
                port.during = undefined;
                await work();
            }
            return inner.embed(texts);
        },
    };
    return port;
}

/** 200 coded cards and one waiting for its first compaction, loaded cold (every rerank asks the embedder). */
async function withOneWaiting(params: Partial<IndexParams>, embedder: EmbedderPort = makeEmbedder(DIMS)): Promise<DeterministicKnowledgeIndexType> {
    const index = await buildIndex(makeDocs(200), makeEmbedder(DIMS), params);
    await index.upsert([FIRST]);
    return loadKnowledgeIndex(index.serialize(), embedder);
}

describe('a compaction during a search', () => {
    const dense = { k: 201, tiers: ['dense' as const] };

    it('regression: a scan keeps every hit, though every card has another node number after it', async () => {
        const plain = await (await withOneWaiting({})).search(Q, dense);
        expect(plain).toHaveLength(201);
        const index = await withOneWaiting({});
        expect(await index.search(Q, { ...dense, budget: inPause(1, () => index.compact()) })).toEqual(plain);
    });

    it('regression: so does a graph walk that recomputes dropped codes', async () => {
        const params = { ...GRAPH, lean: true, efSearch: 201 };
        const plain = await (await withOneWaiting(params)).search(Q, dense);
        expect(plain.length).toBeGreaterThan(150);
        const embedder = interruptible();
        const index = await withOneWaiting(params, embedder);
        embedder.during = () => index.compact();
        expect(await index.search(Q, dense)).toEqual(plain);
        expect(embedder.during).toBeUndefined();
    });

    it('regression: a card that waited for it keeps the vector the rerank began with', async () => {
        const plain = await (await withOneWaiting({})).search(Q, dense);
        const embedder = interruptible();
        const index = await withOneWaiting({}, embedder);
        embedder.during = () => index.compact();
        expect(await index.search(Q, dense)).toEqual(plain);
        expect(embedder.during).toBeUndefined();
    });
});

describe('a write during a search', () => {
    it.each([['by terms or vectors', Q], ['by its key', 'file3.ts']])('regression: a card found %s and removed is no hit', async (_, q) => {
        const index = await buildIndex(makeDocs(200), makeEmbedder(DIMS), {});
        const [best] = await index.search(q, { k: 5 });
        const hits = await index.search(q, { k: 150, budget: inPause(1, () => index.remove([best!.id])) });
        expect(hits).toHaveLength(150);
        expect(hits.map((h) => h.id)).not.toContain(best!.id);
    });
});

describe('takeTermsFrom during a first search', () => {
    const lexical = { k: 10, tiers: ['lexical' as const] };

    it('regression: the search goes on with the terms it is building, and starts no second set', async () => {
        const docs = makeDocs(60);
        const bytes = (await buildIndex(docs, makeEmbedder(DIMS), {})).serialize();
        const [live, next, alone] = [0, 1, 2].map(() => loadKnowledgeIndex(bytes, makeEmbedder(DIMS))) as [DeterministicKnowledgeIndexType, DeterministicKnowledgeIndexType, DeterministicKnowledgeIndexType];
        const want = await alone.search(Q, lexical);
        let pauses = 0;
        const counting: CooperativeBudget = { due: () => true, pause: async () => { if (++pauses === 5) next.takeTermsFrom(live); } };
        expect(await live.search(Q, { ...lexical, budget: counting })).toEqual(want);
        expect(pauses).toBe(docs.length);
        // Built once, by the running search, for the replacement; none in one block for the replaced index.
        pauses = 5;
        expect(await next.search(Q, { ...lexical, budget: counting })).toEqual(want);
        expect(pauses).toBe(5);
        expect(await live.search(Q, { ...lexical, budget: counting })).toEqual(want);
        expect(pauses).toBe(5 + docs.length);
    });
});

describe('a change during a whole-state read', () => {
    it('regression: a digest that a write overtook is not kept', async () => {
        const index = await buildIndex(makeDocs(50), makeEmbedder(DIMS), {});
        const before = index.digest();
        await index.upsert([FIRST]);
        index.remove([FIRST.id]);
        const digest = index.digestCooperative(unhurried);
        index.remove([index.ids()[0]!]);
        expect(await digest).toBe(before);
        expect(index.digest()).toBe(loadKnowledgeIndex(index.serialize()).digest());
    });

    it('regression: a compaction that starts under a changed embedder refuses the bytes being written', async () => {
        const stored = (await buildIndex(makeDocs(60), makeEmbedder(DIMS), {})).serialize();
        const index = loadKnowledgeIndex(stored, makeEmbedder(DIMS, 'fixture-bow/2/16'));
        let compaction: Promise<void> | undefined;
        const held = heldOnce();
        await expect(index.serializeCooperative(inPause(20, () => { compaction = index.compact(held); }))).rejects.toThrow(/changed while/);
        held.go();
        await compaction;
    });

    it('regression: bytes read while a compaction runs and publishes are of one state, or refused', async () => {
        const docs = makeDocs(20);
        const pending = createKnowledgeIndex({ embedder: makeEmbedder(DIMS) });
        await pending.upsert(docs);
        const uncoded = Buffer.from(pending.serialize());
        const coded = Buffer.from((await buildIndex(docs, makeEmbedder(DIMS), {})).serialize());
        // Every card is fitted to the scale, then coded: the compaction publishes right after this pause.
        const last = 2 * docs.length;
        const outcomes = new Set<string>();
        // The read waits once, half-way through the cards, and goes on a few promise turns before to after that moment.
        for (let turns = 0; turns < 12; turns++) {
            const index = loadKnowledgeIndex(uncoded, makeEmbedder(DIMS));
            const reading = heldOnce(docs.length / 2);
            let read: Promise<Buffer | undefined> | undefined;
            await index.compact(inPause(last, () => {
                read = index.serializeCooperative({
                    due: reading.due,
                    pause: async () => { for (let turn = 0; turn < turns; turn++) await undefined; },
                }).then(Buffer.from, () => undefined);
            }));
            const bytes = await read;
            outcomes.add(!bytes ? 'refused' : uncoded.equals(bytes) ? 'before' : coded.equals(bytes) ? 'after' : 'torn');
        }
        expect([...outcomes].sort()).toEqual(['before', 'refused']);
    });
});

describe('a write or a second compaction during a compaction', () => {
    it('regression: a card it coded while the write waited for the vector keeps none, so the bytes are the canonical ones', async () => {
        const docs = makeDocs(30);
        const embedder = interruptible();
        const index = createKnowledgeIndex({ embedder });
        embedder.during = () => index.compact();
        await index.upsert(docs);
        expect(index.serialize()).toEqual((await buildIndex(docs, makeEmbedder(DIMS), {})).serialize());
    });

    it('regression: one that reuses codes keeps their scale when an earlier one publishes another', async () => {
        const docs = makeDocs(30);
        // One component is the whole vector: the largest magnitude there is, so a scale fitted to it differs.
        const peak = { id: 'peak', text: 'peak' };
        /** Still being embedded for its write when the third compaction starts, which therefore embeds it and waits. */
        const late = { id: 'late', text: 'late' };
        let lateWrite: Promise<void> | undefined;
        const bow = makeEmbedder(DIMS);
        const embedder: EmbedderPort = {
            fingerprint: 'peaked', dims: DIMS,
            embed: async (texts) => {
                if (texts[0] === late.text) await lateWrite;
                return (await bow.embed(texts)).map((v, i) => (texts[i] === peak.text ? Float32Array.from(v, (_, d) => (d === 0 ? 1 : 0)) : v));
            },
        };
        const cold = createKnowledgeIndex();
        await cold.upsert(docs);
        const load = () => loadKnowledgeIndex(cold.serialize(), embedder);
        const inTurn = load();
        await inTurn.compact();
        await inTurn.upsert([peak, late]);
        await inTurn.compact();

        const index = load();
        // The second is held after its cards are embedded, while it fits a scale of its own.
        const [a, b, c] = [heldOnce(), heldOnce(docs.length + 2), heldOnce()];
        const first = index.compact(a);
        await new Promise((r) => setImmediate(r));
        await index.upsert([peak]);
        const second = index.compact(b);
        await new Promise((r) => setImmediate(r));
        a.go();
        await first;
        let write!: () => void;
        lateWrite = new Promise((resolve) => { write = resolve; });
        const writing = index.upsert([late]);
        lateWrite = undefined;
        const third = index.compact(c);
        await new Promise((r) => setImmediate(r));
        b.go();
        await second;
        c.go();
        await third;
        write();
        await writing;
        expect(index.digest()).toBe(inTurn.digest());
        expect(index.serialize()).toEqual(inTurn.serialize());
    });
});

describe('exactBelow 20,000, the earlier default, asked for by the caller', () => {
    const compacted = async (index: DeterministicKnowledgeIndexType): Promise<DeterministicKnowledgeIndexType> => {
        const next = loadKnowledgeIndex(index.serialize(), makeEmbedder(DIMS));
        await next.compact();
        return next;
    };

    it('regression: is kept over compactions and stores', async () => {
        const chosen = createKnowledgeIndex({ params: { exactBelow: 20_000 } });
        const other = createKnowledgeIndex({ params: { exactBelow: 200_000 } });
        for (const index of [chosen, other]) await index.upsert(makeDocs(20));
        const twice = await compacted(await compacted(chosen));
        expect(twice.digest()).not.toBe((await compacted(other)).digest());
        // The last byte says it was asked for; a file of an earlier version has none, and takes the current default.
        const early = loadKnowledgeIndex(twice.serialize().subarray(0, -1), makeEmbedder(DIMS));
        expect(early.digest()).toBe(twice.digest());
        expect((await compacted(early)).digest()).toBe((await compacted(other)).digest());
    });
});

test('regression: finding pending vectors does not enumerate compacted cards', async () => {
    const idx = await buildIndex(makeDocs(40), makeEmbedder(DIMS), {});
    const { docs } = (idx as unknown as { _state: { docs: Map<string, unknown> } })._state;
    let scans = 0;
    const values = docs.values.bind(docs);
    docs.values = () => { scans++; return values(); };
    await idx.upsert([{ id: 'pending', text: Q }]);
    expect(await idx.denseCandidates(Q, 5)).toContain('pending');
    expect(scans).toBe(0);
});
