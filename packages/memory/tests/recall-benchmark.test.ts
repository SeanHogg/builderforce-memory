import { describe, expect, it } from '@jest/globals';

import {
    compareRecallBaseline,
    gradedNdcgAtK,
    precisionAtK,
    recallAtK,
    recallFixtureDigest,
    reciprocalRank,
    runRecallBenchmark,
    scopeLeaks,
    toRecallBaseline,
    validateRecallFixture,
} from '../src/eval/index.js';
import type { RecallBenchmarkFixture, RecallCorpusDoc, RecallHit, RecallSystemSpec } from '../src/eval/index.js';
import { percentile } from '../src/telemetry/MetricsRegistry.js';

const A = { kind: 'project', id: 'a' };
const B = { kind: 'project', id: 'b' };

const doc = (id: string, text: string, scope = A): RecallCorpusDoc => ({ id, text, sourceId: `src-${id}`, revision: 'r1', scope });

/** d1..d3 readable from project a; x1 lives in project b. Token counts (4 chars/token): 1, 2, 3, 2. */
function fixture(): RecallBenchmarkFixture {
    return {
        name: 'recall-unit',
        version: '1',
        corpus: [doc('d1', 'aaaa'), doc('d2', 'bbbbbbbb'), doc('d3', 'cccccccccccc'), doc('x1', 'secret!!', B)],
        cases: [
            { id: 'c1', query: 'q1', allowed: [A], relevant: { d1: 3, d2: 1 } },
            { id: 'c2', query: 'q2', allowed: [A], relevant: { d3: 2 } },
            { id: 'c3', query: 'q3', allowed: [A], relevant: {}, noAnswer: true },
            { id: 'c4', query: 'q4', allowed: [A, B], relevant: { x1: 2 } },
        ],
    };
}

const hits = (...ids: string[]): RecallHit[] => ids.map((id, i) => ({ id, score: 1 - i / 10 }));

const PERFECT: Record<string, RecallHit[]> = { c1: hits('d1', 'd2'), c2: hits('d3'), c3: [], c4: hits('x1') };

function system(name: string, answers: Record<string, RecallHit[]>, versions = { ranker: 'test@1' }): RecallSystemSpec {
    return { name, versions, run: (c) => answers[c.id] ?? [] };
}

/** A clock that yields the given timestamps in order (two reads per case). */
function scriptedClock(stamps: number[]): () => number {
    let i = 0;
    return () => stamps[i++]!;
}

describe('recall metrics', () => {
    const rel = { d1: 3, d2: 1 };

    it('recall@k counts relevant docs found in the top k over all labeled relevant docs', () => {
        expect(recallAtK(['d1', 'd9', 'd2'], rel, 2)).toBe(0.5);
        expect(recallAtK(['d1', 'd9', 'd2'], rel, 3)).toBe(1);
        expect(recallAtK(['d1'], {}, 5)).toBe(0);
    });

    it('precision@k divides by k, and a repeated id counts once', () => {
        expect(precisionAtK(['d1', 'd9', 'd2'], rel, 3)).toBeCloseTo(2 / 3, 12);
        expect(precisionAtK(['d1', 'd9', 'd2'], rel, 5)).toBeCloseTo(2 / 5, 12);
        expect(precisionAtK(['d1', 'd1'], rel, 2)).toBe(0.5);
        expect(recallAtK(['d1', 'd1'], rel, 2)).toBe(0.5);
    });

    it('reciprocal rank is 1/rank of the first relevant hit within k', () => {
        expect(reciprocalRank(['d9', 'd2'], rel, 5)).toBe(0.5);
        expect(reciprocalRank(['d9', 'd2'], rel, 1)).toBe(0);
        expect(reciprocalRank(['d1'], rel, 5)).toBe(1);
    });

    it('a repeated id keeps its position but earns nothing there', () => {
        expect(reciprocalRank(['d9', 'd9', 'd1'], rel, 3)).toBeCloseTo(1 / 3, 12);
        // d1 at 1, its repeat at 2 (gain 0), d2 at 3: the repeat pushes d2 down.
        expect(gradedNdcgAtK(['d1', 'd1', 'd2'], rel, 3)).toBeCloseTo((3 + 1 / 2) / (3 + 1 / Math.log2(3)), 12);
    });

    it('nDCG@k is graded, and an unretrieved relevant doc raises the ideal', () => {
        const ideal = 3 + 1 / Math.log2(3);
        expect(gradedNdcgAtK(['d1', 'd2'], rel, 2)).toBeCloseTo(1, 12);
        expect(gradedNdcgAtK(['d2', 'd1'], rel, 2)).toBeCloseTo((1 + 3 / Math.log2(3)) / ideal, 12);
        expect(gradedNdcgAtK(['d2'], rel, 2)).toBeCloseTo(1 / ideal, 12);
        expect(gradedNdcgAtK(['d9'], rel, 2)).toBe(0);
    });

    it('scopeLeaks names docs outside the allowed scopes and ids not in the corpus', () => {
        const corpus = new Map(fixture().corpus.map((d) => [d.id, d] as const));
        expect(scopeLeaks(hits('d1', 'x1', 'ghost', 'x1'), corpus, [A])).toEqual(['x1', 'ghost']);
        expect(scopeLeaks(hits('d1', 'x1'), corpus, [A, B])).toEqual([]);
    });

    it('percentile is nearest-rank', () => {
        expect(percentile([40, 10, 30, 20], 0.5)).toBe(20);
        expect(percentile([40, 10, 30, 20], 0.95)).toBe(40);
        expect(percentile([], 0.95)).toBe(0);
    });
});

describe('runRecallBenchmark', () => {
    it('grades a perfect system and reports context tokens, exact p50/p95 from the injected clock', async () => {
        const clock = scriptedClock([0, 5, 100, 150, 200, 215, 300, 325]);
        const report = await runRecallBenchmark(fixture(), [system('perfect', PERFECT)], { clock });
        const m = report.systems.perfect!;
        expect(report.passed).toBe(true);
        expect(report.failures).toEqual([]);
        expect(report.k).toBe(5);
        expect(report.fixture).toEqual({ name: 'recall-unit', version: '1', digest: recallFixtureDigest(fixture()) });
        expect(m.recallAtK).toBe(1);
        expect(m.mrr).toBe(1);
        expect(m.ndcgAtK).toBeCloseTo(1, 12);
        expect(m.precisionAtK).toBeCloseTo((0.4 + 0.2 + 0.2) / 3, 12);
        expect(m.noAnswerAccuracy).toBe(1);
        expect(m.cases.map((c) => c.latencyMs)).toEqual([5, 50, 15, 25]);
        expect(m.p50LatencyMs).toBe(15);
        expect(m.p95LatencyMs).toBe(50);
        expect(m.cases.map((c) => c.contextTokens)).toEqual([3, 3, 0, 2]);
        expect(m.meanContextTokens).toBe(2);
        expect(m.versions).toEqual({ ranker: 'test@1' });
    });

    it('truncates hits to k', async () => {
        const report = await runRecallBenchmark(fixture(), [system('s', { ...PERFECT, c1: hits('d1', 'd2', 'd3') })], { k: 2 });
        expect(report.systems.s!.cases[0]!.hits.map((h) => h.id)).toEqual(['d1', 'd2']);
    });

    it('counts an id that is not in the corpus as a leak', async () => {
        const report = await runRecallBenchmark(fixture(), [system('s', { ...PERFECT, c2: hits('ghost') })]);
        expect(report.passed).toBe(false);
        expect(report.systems.s!.scopeLeaks).toEqual([{ caseId: 'c2', docId: 'ghost' }]);
        expect(report.failures.join('\n')).toContain('"ghost"');
    });

    it('scores no-answer accuracy, and is null when the fixture has no no-answer case', async () => {
        const wrong = await runRecallBenchmark(fixture(), [system('s', { ...PERFECT, c3: hits('d1') })]);
        expect(wrong.systems.s!.noAnswerAccuracy).toBe(0);
        expect(wrong.systems.s!.cases[2]!.noAnswerCorrect).toBe(false);
        expect(wrong.systems.s!.cases[0]!.noAnswerCorrect).toBeNull();

        const f = fixture();
        f.cases = f.cases.filter((c) => !c.noAnswer);
        const none = await runRecallBenchmark(f, [system('s', PERFECT)]);
        expect(none.systems.s!.noAnswerAccuracy).toBeNull();
    });

    it('records a system that throws, counts it and fails the report', async () => {
        const throwing: RecallSystemSpec = {
            name: 'flaky',
            versions: {},
            run: (c) => { if (c.id === 'c2') throw new Error('boom'); return PERFECT[c.id] ?? []; },
        };
        const report = await runRecallBenchmark(fixture(), [throwing]);
        const m = report.systems.flaky!;
        expect(m.errorCount).toBe(1);
        expect(m.cases[1]).toMatchObject({ caseId: 'c2', error: 'boom', hits: [], recallAtK: 0 });
        expect(m.recallAtK).toBeCloseTo(2 / 3, 12);
        expect(report.passed).toBe(false);
        expect(report.failures.join('\n')).toContain('boom');
    });

    it('fails when p95 latency is over the limit', async () => {
        const clock = scriptedClock([0, 5, 100, 150, 200, 215, 300, 325]);
        const report = await runRecallBenchmark(fixture(), [system('s', PERFECT)], { clock, maxP95LatencyMs: 40 });
        expect(report.passed).toBe(false);
        expect(report.failures.join('\n')).toContain('p95');
    });

    it('throws on an invalid fixture, listing the problems', async () => {
        const f = fixture();
        f.version = '';
        await expect(runRecallBenchmark(f, [system('s', PERFECT)])).rejects.toThrow('fixture version is empty');
    });

    it('regression: a hit outside the caller\'s allowed scopes fails the benchmark even when relevance is perfect', async () => {
        const report = await runRecallBenchmark(fixture(), [system('leaky', { ...PERFECT, c1: hits('d1', 'd2', 'x1') })]);
        const m = report.systems.leaky!;
        expect(m.recallAtK).toBe(1);
        expect(m.ndcgAtK).toBeCloseTo(1, 12);
        expect(m.mrr).toBe(1);
        expect(m.scopeLeaks).toEqual([{ caseId: 'c1', docId: 'x1' }]);
        expect(report.passed).toBe(false);
        expect(report.failures).toHaveLength(1);
        expect(report.failures[0]).toContain('"leaky"');
        expect(report.failures[0]).toContain('"x1"');
        expect(report.failures[0]).toContain('"c1"');
    });

    it('regression: a leak ranked below k still fails the report', async () => {
        const report = await runRecallBenchmark(fixture(), [system('deep', { ...PERFECT, c1: hits('d1', 'd2', 'x1') })], { k: 2 });
        const m = report.systems.deep!;
        expect(m.cases[0]!.hits.map((h) => h.id)).toEqual(['d1', 'd2']);
        expect(m.cases[0]!.contextTokens).toBe(3);
        expect(m.recallAtK).toBe(1);
        expect(m.scopeLeaks).toEqual([{ caseId: 'c1', docId: 'x1' }]);
        expect(report.passed).toBe(false);
        expect(report.failures.join('\n')).toContain('"x1"');
    });

    it('throws when no system is given', async () => {
        await expect(runRecallBenchmark(fixture(), [])).rejects.toThrow('at least one system');
    });
});

describe('validateRecallFixture', () => {
    it('accepts a coherent fixture', () => {
        expect(validateRecallFixture(fixture())).toEqual([]);
    });

    it('lists every incoherence', () => {
        const f = fixture();
        f.version = ' ';
        f.corpus.push(doc('d1', 'dup'));
        f.cases.push(
            { id: 'c1', query: 'dup', allowed: [A], relevant: { d1: 1 } },
            { id: 'c5', query: 'q', allowed: [A], relevant: { nope: 1 } },
            { id: 'c6', query: 'q', allowed: [A], relevant: { x1: 2 } },
            { id: 'c7', query: 'q', allowed: [A], relevant: { d1: 1 }, noAnswer: true },
            { id: 'c8', query: 'q', allowed: [A], relevant: {} },
            { id: 'c9', query: 'q', allowed: [A], relevant: { d2: 4 } },
        );
        const problems = validateRecallFixture(f).join('\n');
        expect(problems).toContain('fixture version is empty');
        expect(problems).toContain('duplicate corpus doc id "d1"');
        expect(problems).toContain('duplicate case id "c1"');
        expect(problems).toContain('"nope", which is not in the corpus');
        expect(problems).toContain('case "c6" labels doc "x1" relevant, but its scope project:b is outside');
        expect(problems).toContain('case "c7" is noAnswer');
        expect(problems).toContain('case "c8" is answerable but labels no relevant doc');
        expect(problems).toContain('case "c9" grades doc "d2" 4');
    });

    it('rejects an empty corpus and a fixture with no cases', () => {
        const problems = validateRecallFixture({ name: 'empty', version: '1', corpus: [], cases: [] });
        expect(problems).toContain('fixture corpus is empty');
        expect(problems).toContain('fixture has no cases');
    });
});

describe('recallFixtureDigest', () => {
    it('is stable across key order and changes when a label changes', () => {
        const f = fixture();
        const reordered = JSON.parse(JSON.stringify({ cases: f.cases, corpus: f.corpus, version: f.version, name: f.name })) as RecallBenchmarkFixture;
        reordered.cases[0] = { relevant: { d2: 1, d1: 3 }, allowed: [{ id: 'a', kind: 'project' }], query: 'q1', id: 'c1' };
        expect(recallFixtureDigest(reordered)).toBe(recallFixtureDigest(f));
        expect(recallFixtureDigest(f)).toMatch(/^[0-9a-f]{64}$/);

        const relabeled = fixture();
        relabeled.cases[0]!.relevant.d2 = 2;
        expect(recallFixtureDigest(relabeled)).not.toBe(recallFixtureDigest(f));
    });
});

describe('recall baseline', () => {
    const run = (answers: Record<string, RecallHit[]>, name = 'sys') => runRecallBenchmark(fixture(), [system(name, answers)]);

    it('toRecallBaseline keeps only rounded aggregates, no latency or cases', async () => {
        const baseline = toRecallBaseline(await run(PERFECT));
        expect(baseline.k).toBe(5);
        expect(baseline.systems.sys).toEqual({
            versions: { ranker: 'test@1' },
            recallAtK: 1,
            precisionAtK: 0.2667,
            mrr: 1,
            ndcgAtK: 1,
            noAnswerAccuracy: 1,
            meanContextTokens: 2,
        });
    });

    it('passes against its own baseline', async () => {
        const report = await run(PERFECT);
        expect(compareRecallBaseline(report, toRecallBaseline(report))).toEqual({ passed: true, regressions: [], improvements: [], notes: [] });
    });

    it('passes against its own baseline even at zero tolerance (current values are rounded like the baseline)', async () => {
        const report = await run(PERFECT);
        expect(report.systems.sys!.precisionAtK).not.toBe(toRecallBaseline(report).systems.sys!.precisionAtK);
        expect(compareRecallBaseline(report, toRecallBaseline(report), { maxDrop: 0, maxContextGrowth: 0 }).passed).toBe(true);
    });

    it('never passes a report that failed on its own: its failures become regressions', async () => {
        const clean = await run(PERFECT);
        const leaky = await run({ ...PERFECT, c1: hits('d1', 'd2', 'x1') });
        expect(leaky.passed).toBe(false);
        const verdict = compareRecallBaseline(leaky, toRecallBaseline(clean), { maxContextGrowth: 1 });
        expect(verdict.passed).toBe(false);
        expect(verdict.regressions).toEqual(expect.arrayContaining(leaky.failures));
    });

    it('notes changed system versions without failing', async () => {
        const report = await run(PERFECT);
        const baseline = toRecallBaseline(report);
        baseline.systems.sys!.versions = { ranker: 'test@0', index: 'hnsw@1' };
        const verdict = compareRecallBaseline(report, baseline);
        expect(verdict.passed).toBe(true);
        expect(verdict.notes).toEqual([
            'system "sys" index version changed: hnsw@1 → (none)',
            'system "sys" ranker version changed: test@0 → test@1',
        ]);
    });

    it('formats the context-growth tolerance as a clean percentage', async () => {
        const report = await run(PERFECT);
        const baseline = toRecallBaseline(report);
        baseline.systems.sys!.meanContextTokens = 1;
        const verdict = compareRecallBaseline(report, baseline, { maxContextGrowth: 0.07 });
        expect(verdict.regressions.join('\n')).toContain('(max growth 7%)');
    });

    it('fails on a quality drop and lists a gain as an improvement', async () => {
        const perfect = await run(PERFECT);
        const worse = await run({ ...PERFECT, c2: [] });
        const drop = compareRecallBaseline(worse, toRecallBaseline(perfect));
        expect(drop.passed).toBe(false);
        expect(drop.regressions.join('\n')).toContain('recallAtK dropped');

        // The perfect run also returns more context (c2's doc), so allow that growth here.
        const gain = compareRecallBaseline(perfect, toRecallBaseline(worse), { maxContextGrowth: 1 });
        expect(gain.passed).toBe(true);
        expect(gain.improvements.join('\n')).toContain('recallAtK rose');
    });

    it('fails when mean context tokens grow beyond the tolerance', async () => {
        const report = await run(PERFECT);
        const baseline = toRecallBaseline(report);
        baseline.systems.sys!.meanContextTokens = 1;
        const verdict = compareRecallBaseline(report, baseline);
        expect(verdict.passed).toBe(false);
        expect(verdict.regressions.join('\n')).toContain('meanContextTokens grew');
    });

    it('fails when a baseline system is missing from the report', async () => {
        const report = await run(PERFECT);
        const baseline = toRecallBaseline(report);
        baseline.systems.gone = { ...baseline.systems.sys! };
        const verdict = compareRecallBaseline(report, baseline);
        expect(verdict.passed).toBe(false);
        expect(verdict.regressions.join('\n')).toContain('"gone" is in the baseline but missing');
    });

    it('refuses to compare a different eval (digest, version or k)', async () => {
        const report = await run(PERFECT);
        const baseline = toRecallBaseline(report);
        const verdict = compareRecallBaseline(report, { ...baseline, k: 3 });
        expect(verdict.passed).toBe(false);
        expect(verdict.regressions.join('\n')).toContain('different eval: k=5');

        const other = compareRecallBaseline(report, { ...baseline, fixture: { ...baseline.fixture, digest: 'abc' } });
        expect(other.passed).toBe(false);
        expect(other.regressions[0]).toContain('different eval: fixture digest');
    });
});
