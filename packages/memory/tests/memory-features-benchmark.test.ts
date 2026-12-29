/** tests/memory-features-benchmark.test.ts — the opt-in signals must not lose to today's ranking on a small labelled fixture. */

import 'fake-indexeddb/auto';
import { runRecallBenchmark, type RecallBenchmarkFixture, type RecallSystemSpec } from '../src/eval/index.js';
import { MemoryStore, type RankedRecallOptions } from '../src/memory/MemoryStore.js';

const NOW = Date.UTC(2024, 5, 15);
const mine = { kind: 'user', id: 'me' };
const other = { kind: 'user', id: 'other' };
const doc = (id: string, text: string, month: number, scope = mine) =>
    ({ id, text, sourceId: id, revision: '1', scope, metadata: { timestamp: Date.UTC(2024, month - 1, 5) } });

const fixture: RecallBenchmarkFixture = {
    name: 'memory-features', version: '1',
    corpus: [
        doc('move', 'Alice moved to Lisbon for the new job', 3),
        doc('office', 'the Lisbon office is on the fourth floor', 4),
        doc('trip-march', 'the team trip was a hike in the hills', 3),
        doc('trip-june', 'the team trip was a boat tour', 6),
        doc('stack', 'the api is written in TypeScript and runs on Workers', 5),
        doc('foreign', 'Alice from another account moved to Oslo', 5, other),
    ],
    cases: [
        { id: 'entity', query: 'what do we know about alice', allowed: [mine], relevant: { move: 2, office: 1 } },
        { id: 'time', query: 'what was the team trip in March 2024', allowed: [mine], relevant: { 'trip-march': 3 } },
        { id: 'plain', query: 'what is the api written in', allowed: [mine], relevant: { stack: 3 } },
    ],
};

function system(name: string, ranking: RankedRecallOptions): RecallSystemSpec {
    let store: MemoryStore;
    return {
        name, versions: {},
        prepare: async (c) => {
            store = new MemoryStore({ dbName: `features-${name}-${c.id}` });
            await store.importAll(fixture.corpus
                .filter((d) => c.allowed.some((scope) => scope.id === d.scope.id))
                .map((d) => ({ key: d.id, content: d.text, timestamp: d.metadata!['timestamp'] as number })), 'overwrite');
        },
        run: async (c) => (await store.recallRanked(c.query, 2, undefined, { now: NOW, ...ranking })).hits
            .map((h) => ({ id: h.entry.key, score: h.score })),
    };
}

it('all signals together are at least as good as the current ranking, with no leak', async () => {
    const current = { importanceWeight: true, recencyHalfLifeDays: 90 };
    const all = { ...current, entityWeight: 0.2, timeAware: true, contentTerms: true };
    const report = await runRecallBenchmark(fixture, [system('current', current), system('all', all)], { k: 2 });
    expect(report.failures).toEqual([]);
    const { current: before, all: after } = report.systems;
    expect(after!.recallAtK).toBeGreaterThanOrEqual(before!.recallAtK);
    expect(after!.ndcgAtK).toBeGreaterThanOrEqual(before!.ndcgAtK);
    expect(after!.recallAtK).toBe(1);
});
