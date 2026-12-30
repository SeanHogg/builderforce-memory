/**
 * tests/context-signals.test.ts — the signals a fact gets from its surroundings (`contextWeight`,
 * `speakerBoost`), the per-query score scaling (`fusion: 'relative'`), and the tokenizer switch.
 */

import 'fake-indexeddb/auto';
import { MemoryStore } from '../src/memory/MemoryStore.js';
import { adjacentFacts, speakerOf, withNeighbours } from '../src/retrieval/contextSignals.js';
import { rankArms } from '../src/retrieval/hybridRank.js';
import { hybridRetrieve, type HybridRetrieveOptions, type RetrievalCandidate } from '../src/retrieval/index.js';

const T0 = Date.UTC(2026, 0, 1);
const MINUTE = 60_000;

const turn = (id: string, text: string, minutes = 0, seq = 0): RetrievalCandidate =>
    ({ id, text, timestamp: T0 + minutes * MINUTE, seq });
const ids = (query: string, facts: RetrievalCandidate[], opts: HybridRetrieveOptions): string[] =>
    hybridRetrieve({ text: query }, facts, { fusion: 'weighted', ...opts }).map((hit) => hit.id);

describe('contextWeight', () => {
    const chat = [
        turn('ask', 'Ann: when is the Oslo trip?', 0, 1),
        turn('reply', 'Bob: in May', 0, 2),
        turn('later', 'Ann: sounds lovely', 0, 3),
    ];

    it('finds a reply through the message it answers, and goes no further than one step', () => {
        expect(ids('Oslo trip', chat, {})).toEqual(['ask']);
        expect(ids('Oslo trip', chat, { contextWeight: 0.5 })).toEqual(['ask', 'reply']);
    });

    it('orders equal timestamps by seq, not by input order', () => {
        const [ask, reply, later] = chat;
        expect(ids('Oslo trip', [later!, ask!, reply!], { contextWeight: 0.5 })).toEqual(['ask', 'reply']);
    });

    it('links turns up to 30 minutes apart', () => {
        expect(adjacentFacts([turn('a', 'Ann: one'), turn('b', 'Bob: two', 30)]).get('a')).toEqual(['b']);
        expect(adjacentFacts([turn('a', 'Ann: one'), turn('b', 'Bob: two', 31)]).size).toBe(0);
    });

    it('does not link facts without a timestamp or without a speaker', () => {
        expect(adjacentFacts([{ id: 'a', text: 'Ann: one' }, { id: 'b', text: 'Bob: two' }]).size).toBe(0);
        expect(adjacentFacts([turn('a', 'uses pnpm'), turn('b', 'runs on Node 18')]).size).toBe(0);
        expect(adjacentFacts([turn('a', 'Decision: use Postgres'), turn('b', 'Note: lunch is at noon')]).size).toBe(0);
    });

    it('takes nothing from a filtered-out neighbour', () => {
        expect(ids('Oslo trip', chat, { contextWeight: 0.5, filter: (c) => c.id !== 'ask' })).toEqual([]);
    });

    it('lends nothing from a negative score', () => {
        const adjacent = new Map([['a', ['b']], ['b', ['a']]]);
        expect(withNeighbours([{ id: 'a', score: -0.4 }], adjacent, 0.5)).toEqual([]);
    });
});

describe('speakerBoost', () => {
    const facts = [turn('a-bob', 'Bob: I paint'), turn('b-ann', 'Ann: I paint', 60 * 24)];

    it('favours what the person the query names said', () => {
        expect(ids('What does Ann paint?', facts, {})[0]).toBe('b-ann');
        // Without her name in the terms, only the boost can tell the two apart.
        const paintOnly = { bm25: { tokenize: (text: string) => text.toLowerCase().match(/paint/g) ?? [] } };
        expect(ids('What does Ann paint?', facts, paintOnly)[0]).toBe('a-bob');
        expect(ids("What are Ann's paint colours?", facts, { ...paintOnly, speakerBoost: 1.5 })[0]).toBe('b-ann');
    });

    it('applies beside a time window', () => {
        const timeWindow = { from: T0, to: T0 + 2 * 24 * 60 * MINUTE };
        const score = (opts: HybridRetrieveOptions): number =>
            hybridRetrieve({ text: 'Ann paint' }, [facts[1]!], { fusion: 'weighted', timeWindow, ...opts })[0]!.score;
        expect(score({ speakerBoost: 2 })).toBeCloseTo(2 * score({}));
    });

    it('reads a name only from the start of a fact', () => {
        expect(speakerOf('Zoë: hi')).toBe('zoë');
        expect(speakerOf('see Ann: hi')).toBeUndefined();
        expect(speakerOf('https://example.com')).toBeUndefined();
        expect(speakerOf('TODO: call Ann')).toBeUndefined();
    });
});

describe("fusion: 'relative'", () => {
    const candidateOf = (id: string): RetrievalCandidate => ({ id, text: id });
    const fused = (dense: [string, number][], sparse: [string, number][]) => Object.fromEntries(rankArms(
        { dense: dense.map(([id, score]) => ({ id, score })), sparse: sparse.map(([id, score]) => ({ id, score })) },
        candidateOf, undefined, { fusion: 'relative', denseWeight: 0.5, sparseWeight: 0.5 },
    ).map(({ id, score }) => [id, score]));

    it('scales each arm to its own range', () => {
        expect(fused([['a', 0.9], ['b', 0.8], ['c', 0.7]], [['b', 10], ['c', 5]]))
            .toEqual({ a: expect.closeTo(0.5), b: expect.closeTo(0.75), c: expect.closeTo(0.25) });
    });

    it('handles a single hit, equal scores and an empty arm', () => {
        expect(fused([['a', 0.2]], [])).toEqual({ a: 0.5 });
        expect(fused([['a', 0.2], ['b', 0.2]], [])).toEqual({ a: 0.5, b: 0.5 });
        expect(fused([], [['a', 3]])).toEqual({ a: 0.5 });
        expect(fused([], [])).toEqual({});
    });
});

test('with every new option at its off value the ranking is unchanged', () => {
    const facts = [turn('a', 'Ann: the Oslo trip', 0, 1), turn('b', 'Bob: trips are fun', 1, 2), turn('c', 'Ann: ok', 2, 3)];
    const off = { stemTerms: false, contextWeight: 0, speakerBoost: 1 };
    const query = { text: 'What trip did Ann take?' };
    expect(hybridRetrieve(query, facts, off)).toEqual(hybridRetrieve(query, facts));
});

test('switching tokenizers on one store gives the same results as a fresh store', async () => {
    let db = 0;
    const open = async (): Promise<MemoryStore> => {
        const store = new MemoryStore({ dbName: `tokenizer-switch-${db++}` });
        await store.remember('moved', 'She moved house');
        await store.remember('trips', 'Two trips were booked');
        return store;
    };
    const recall = async (store: MemoryStore, opts: HybridRetrieveOptions): Promise<string[]> =>
        (await store.recallRanked('moving for the trip', 5, undefined, opts)).hits.map(({ entry }) => entry.key).sort();
    const shared = await open();
    const steps: [HybridRetrieveOptions, string[]][] = [
        [{ contentTerms: true }, ['trips']], [{ stemTerms: true }, ['moved', 'trips']], [{ contentTerms: true }, ['trips']],
    ];
    for (const [opts, expected] of steps) {
        expect(await recall(shared, opts)).toEqual(expected);
        expect(await recall(await open(), opts)).toEqual(expected);
    }
});
