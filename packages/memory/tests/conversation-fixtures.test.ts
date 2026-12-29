/** tests/conversation-fixtures.test.ts — public dataset formats as recall fixtures, and `prepare` timing. */

import { fromLoCoMo, fromLongMemEval, runRecallBenchmark, validateRecallFixture, type LongMemEvalRow } from '../src/eval/index.js';

const row = (question_id: string, over: Partial<LongMemEvalRow> = {}): LongMemEvalRow => ({
    question_id,
    question_type: 'single-session-user',
    question: 'Where did I move?',
    answer: 'Rome',
    question_date: '2023/05/30 (Tue) 23:40',
    haystack_dates: ['2023/05/20 (Sat) 02:21', '2023/05/20 (Sat) 02:21', 'unknown'],
    haystack_session_ids: ['s1', 's1', 's2'],
    haystack_sessions: [[{ role: 'user', content: 'I moved to Rome' }, { role: 'assistant', content: 'Nice' }], [], [{ role: 'user', content: 'Hi' }]],
    answer_session_ids: ['s1'],
    ...over,
});

it('LongMemEval: one document per session, one scope per question', () => {
    const { fixture, skipped, undated } = fromLongMemEval([row('q1'), row('q2_abs'), row('q3', { answer_session_ids: ['missing'] })]);
    expect(validateRecallFixture(fixture)).toEqual([]);
    expect({ skipped, undated }).toEqual({ skipped: 2, undated: 2 });
    expect(fixture.corpus.filter((d) => d.scope.id === 'q1')).toEqual([
        { id: 'q1/s1', text: 'user: I moved to Rome\nassistant: Nice', sourceId: 's1', revision: '1', scope: { kind: 'question', id: 'q1' }, metadata: { timestamp: Date.UTC(2023, 4, 20, 2, 21) } },
        { id: 'q1/s2', text: 'user: Hi', sourceId: 's2', revision: '1', scope: { kind: 'question', id: 'q1' } },
    ]);
    expect(fixture.cases).toEqual([{
        id: 'q1', query: 'Where did I move?', tags: ['single-session-user'], askedAt: Date.UTC(2023, 4, 30, 23, 40),
        allowed: [{ kind: 'question', id: 'q1' }], relevant: { 'q1/s1': 1 },
    }]);
});

it('LoCoMo: one document per turn, evidence split on every separator the data uses', () => {
    const { fixture, skipped, undated } = fromLoCoMo([{
        sample_id: 'conv-1',
        conversation: {
            speaker_a: 'Ann',
            session_1_date_time: '1:56 pm on 8 May, 2023',
            session_1: [{ speaker: 'Ann', dia_id: 'D1:1', text: 'Hi' }, { speaker: 'Bo', dia_id: 'D1:2', text: 'Look', blip_caption: 'a dog' }],
            session_2_date_time: '12:05 am on 9 June, 2023',
            session_2: [{ speaker: 'Ann', dia_id: 'D2:1', text: 'Bye' }],
            session_3_date_time: 'some day',
            session_3: [],
        },
        qa: [
            { question: 'a', evidence: ['D1:1; D1:2, D2:1'], category: 1 },
            { question: 'b', evidence: ['D1:1 D2:1', 'D'], category: 2 },
            { question: 'c', evidence: ['D9:9'], category: 5 },
            { question: 'd', category: 5 },
        ],
    }]);
    expect(validateRecallFixture(fixture)).toEqual([]);
    expect({ skipped, undated }).toEqual({ skipped: 2, undated: 1 });
    expect(fixture.corpus.map((d) => [d.id, d.text, d.metadata?.timestamp])).toEqual([
        ['conv-1/D1:1', 'Ann: Hi', Date.UTC(2023, 4, 8, 13, 56)],
        ['conv-1/D1:2', 'Bo: Look [image: a dog]', Date.UTC(2023, 4, 8, 13, 56)],
        ['conv-1/D2:1', 'Ann: Bye', Date.UTC(2023, 5, 9, 0, 5)],
    ]);
    expect(fixture.cases.map((c) => [Object.keys(c.relevant).length, c.askedAt, c.tags])).toEqual([
        [3, Date.UTC(2023, 5, 9, 0, 5), ['category-1']],
        [2, Date.UTC(2023, 5, 9, 0, 5), ['category-2']],
    ]);
});

it('allQuestions keeps abstentions and unlabeled questions, with their documents and dates', () => {
    const long = fromLongMemEval([row('q1_abs', { answer_session_ids: ['missing'] })], { allQuestions: true });
    expect(validateRecallFixture(long.fixture)).toEqual([]);
    expect({ skipped: long.skipped, undated: long.undated }).toEqual({ skipped: 0, undated: 1 });
    expect(long.fixture.corpus.map((d) => d.id)).toEqual(['q1_abs/s1', 'q1_abs/s2']);
    expect(long.fixture.cases).toEqual([expect.objectContaining({ id: 'q1_abs', noAnswer: true, relevant: {}, askedAt: Date.UTC(2023, 4, 30, 23, 40) })]);

    const turns = [{ speaker: 'Ann', dia_id: 'D1:1', text: 'Hi' }];
    const loco = fromLoCoMo([{
        sample_id: 'c',
        conversation: { session_1_date_time: '1:56 pm on 8 May, 2023', session_1: turns },
        qa: [{ question: 'a', answer: 2022, evidence: ['D1:1'], category: 2 }, { question: 'b', category: 4 }],
    }], { allQuestions: true });
    expect(validateRecallFixture(loco.fixture)).toEqual([]);
    expect(loco.skipped).toBe(0);
    expect(loco.fixture.cases.map((c) => [c.id, c.noAnswer, c.relevant])).toEqual([
        ['c/q0', undefined, { 'c/D1:1': 1 }],
        ['c/q1', true, {}],
    ]);
});

it('prepare runs before each case and is not counted as latency', async () => {
    const { fixture } = fromLongMemEval([row('q1')]);
    let time = 0;
    const order: string[] = [];
    const report = await runRecallBenchmark(fixture, [{
        name: 's', versions: {},
        prepare: () => { order.push('prepare'); time += 1_000; },
        run: () => { order.push('run'); time += 7; return []; },
    }], { clock: () => time });
    expect(order).toEqual(['prepare', 'run']);
    expect(report.systems['s']!.p50LatencyMs).toBe(7);
});

it('a failing prepare fails the case, not the run', async () => {
    const { fixture } = fromLongMemEval([row('q1')]);
    const report = await runRecallBenchmark(fixture, [{ name: 's', versions: {}, prepare: () => { throw new Error('no data'); }, run: () => [] }]);
    expect(report.passed).toBe(false);
    expect(report.failures.join()).toContain('no data');
});
