import assert from 'node:assert/strict';
import { appendFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, test } from 'node:test';
import { fill, loCoMoDate, longMemEvalDate, PROTOCOLS, pythonString } from './answer-protocols.bench.mjs';
import { gradeAll, loadQuestions, projectTokens, readProgress, recallMemories, summarize, wilson } from './answers.bench.mjs';

const { official, mem0 } = PROTOCOLS;
const realFetch = globalThis.fetch;
let dir;
beforeEach(() => { dir = mkdtempSync(join(tmpdir(), 'bench-answers-')); });
afterEach(() => { globalThis.fetch = realFetch; rmSync(dir, { recursive: true }); });

const TIME = Date.UTC(2023, 4, 8, 13, 56);
const question = (id, over = {}) => ({ id, dataset: 'longmemeval', type: 'multi-session', text: `Question ${id}?`, gold: 'Rome', askedAt: TIME, ...over });
const isJudge = body => body.messages.at(-1).content.includes('Is the model response correct?');
const reply = (content, finish_reason = 'stop') => Response.json({ choices: [{ message: { content }, finish_reason }], usage: { prompt_tokens: 100, completion_tokens: 5 } });

/** Answers every request with `respond(body, callNumber)`, and records the bodies. */
function stubFetch(respond) {
    const bodies = [];
    globalThis.fetch = async (_, { body }) => {
        bodies.push(JSON.parse(body));
        return respond(bodies.at(-1), bodies.length);
    };
    return bodies;
}

const run = (over = {}) => ({
    protocol: official, answerModel: 'gpt-4o', judgeModel: 'gpt-4o', concurrency: 1, maxTotalTokens: 1e9, sleep: async () => {},
    client: { baseUrl: 'http://stub', apiKey: 'none' }, progressFile: join(dir, 'progress.jsonl'), ...over,
});
const recalledFor = questions => new Map(questions.map(({ id }) => [id, [{ text: 'user: I moved to Rome', timestamp: TIME }]]));
const grade = (questions, over) => gradeAll(run(over), questions, recalledFor(questions));

test('prompts are filled in one pass, so braces in a memory stay as they are', () => {
    assert.equal(fill('{{"a": 1}} {memories}', { memories: 'use {question} and {{x}}' }), '{"a": 1} use {question} and {{x}}');
    assert.throws(() => fill('{missing}', {}), /missing/);
    assert.equal(pythonString('X = 1\nPROMPT = """a\n{b}"""\n', 'PROMPT'), 'a\n{b}');
    assert.throws(() => pythonString('PROMPT = """a\\n"""', 'PROMPT'), /escape/);
    assert.throws(() => pythonString('', 'PROMPT'), /not found/);
});

test('dates are written as the datasets write them', () => {
    assert.equal(longMemEvalDate(TIME), '2023/05/08 (Mon) 13:56');
    assert.equal(loCoMoDate(TIME), '1:56 pm on 8 May, 2023');
    assert.equal(loCoMoDate(Date.UTC(2023, 5, 9, 0, 5)), '12:05 am on 9 June, 2023');
});

test('verdicts: a missing one is null, not wrong', () => {
    assert.deepEqual(['Yes.', 'No', ' '].map(official.parseVerdict), [true, false, null]);
    const long = text => mem0.parseVerdict(text, 'longmemeval');
    assert.deepEqual([long('<judge_thinking>no, wait</judge_thinking>\nyes'), long('yes at first\nno'), long('Verdict: yes'), long('unsure')], [true, false, true, null]);
    const loco = text => mem0.parseVerdict(text, 'locomo');
    assert.deepEqual([loco('{"label":"correct"}'), loco('{"final":{"label":"WRONG"}}'), loco('CORRECT'), loco('{}')], [true, false, null, null]);
});

test('mem0: reasoning is stripped, evidence is absent, and gpt-5 gets no temperature', () => {
    assert.equal(mem0.parseAnswer('<mem_thinking>ANSWER: no</mem_thinking> so ANSWER: Rome '), 'Rome');
    const prompts = mem0.readPrompts('locomo', [
        'ANSWER_GENERATION_PROMPT = """{reference_date}|{memories}|{question}"""', 'JUDGE_SYSTEM_PROMPT = "JSON only"',
        '_JUDGE_TEMPLATE = """{evidence_section}{evidence_rule}{evidence_wrong_clause}{{question}}|{{answer}}|{{response}}"""',
    ].join('\n'));
    const q = question('q', { dataset: 'locomo', category: 3, gold: 'Rome; or Paris', text: 'Where {x}?' });
    const answer = mem0.answerRequest({ question: q, memories: [{ text: 'a {b}', timestamp: TIME }], model: 'gpt-5', prompts });
    assert.match(answer.messages[0].content, /^1:56 pm on 8 May, 2023\|.*\n\n\(Monday, May 08, 2023\) a \{b\}\|Where \{x\}\?$/);
    assert.deepEqual([answer.extra, answer.temperature, answer.maxTokens], [{ max_completion_tokens: 4096 }, undefined, undefined]);
    const judge = mem0.judgeRequest({ question: q, response: 'R', model: 'gpt-5', prompts });
    assert.deepEqual(judge.messages, [{ role: 'system', content: 'JSON only' }, { role: 'user', content: 'Where {x}?|Rome|R' }]);
    assert.deepEqual(judge.extra, { max_completion_tokens: 4096, response_format: { type: 'json_object' } });
});

test('official: abstentions have their own judge prompt, and a reasoning judge a larger limit', () => {
    const judge = (over, model) => official.judgeRequest({ question: question('q', over), response: 'R', model });
    assert.match(judge({ abstains: true }, 'gpt-4o').messages[0].content, /unanswerable/);
    assert.equal(judge({}, 'gpt-4o').maxTokens, 10);
    assert.equal(judge({}, 'openai/gpt-oss-120b').maxTokens, 4096);
    assert.equal(judge({}, 'nvidia/nemotron-3-ultra-550b-a55b:free').maxTokens, 4096);
    assert.equal(official.deviations({ answerModel: 'gpt-4o', judgeModel: 'gpt-oss-120b' }).length, 3);
    assert.throws(() => judge({ type: 'new-type' }, 'gpt-4o'), /new-type/);
});

test('LoCoMo leaves out category 5 and recalls oldest first', async () => {
    const samples = [{
        sample_id: 'c',
        conversation: {
            session_1_date_time: '1:56 pm on 8 May, 2023', session_1: [{ speaker: 'Ann', dia_id: 'D1:1', text: 'Trip to Rome' }],
            session_2_date_time: '1:56 pm on 9 May, 2023', session_2: [{ speaker: 'Ann', dia_id: 'D2:1', text: 'Rome trip, Rome trip' }],
        },
        qa: [{ question: 'Rome trip?', answer: 2022, category: 2 }, { question: 'b', category: 5 }],
    }];
    const { fixture, questions } = loadQuestions('locomo', mem0, samples);
    assert.deepEqual(questions.map(q => [q.id, q.type, q.gold]), [['c/q0', 'temporal', '2022']]);
    const recalled = await recallMemories(fixture, questions, 5, { contentTerms: true });
    assert.deepEqual(recalled.get('c/q0').map(m => m.text), ['Ann: Trip to Rome', 'Ann: Rome trip, Rome trip']);
});

test('a rate limit is retried; a refused request is not', async () => {
    const waits = [];
    const sleep = async ms => { waits.push(ms); };
    stubFetch((body, call) => call < 3 ? new Response('slow down', { status: 429 }) : reply(isJudge(body) ? 'yes' : 'Rome'));
    assert.equal((await grade([question('a')], { sleep })).graded[0].correct, true);
    assert.deepEqual(waits, [1000, 2000]);
    const refused = stubFetch(() => new Response('bad', { status: 400 }));
    assert.equal((await grade([question('b')])).errors.length, 1);
    assert.equal(refused.length, 1);
});

test('a success reply with no completion in it is retried, then an error, never an empty answer', async () => {
    const replies = [new Response('{"choices":[{"mess'), Response.json({ error: { message: 'overloaded' } })];
    stubFetch(body => replies.shift() ?? reply(isJudge(body) ? 'yes' : 'Rome'));
    assert.equal((await grade([question('a')])).graded[0].correct, true);
    const bodies = stubFetch(() => Response.json({ error: { message: 'overloaded' } }));
    const { graded, errors } = await grade([question('b')]);
    assert.deepEqual([graded.length, errors.length, bodies.length], [0, 1, 5]);
});

test('failures are errors, never wrong answers, and are tried again on the next run', async () => {
    const questions = [question('a'), question('b')];
    stubFetch(body => isJudge(body) && body.messages[0].content.includes('Question b') ? reply('') : reply(isJudge(body) ? 'no' : 'Paris'));
    const first = await grade(questions);
    assert.deepEqual(first.graded.map(l => [l.id, l.correct]), [['a', false]]);
    assert.deepEqual(first.errors.map(l => l.id), ['b']);
    const bodies = stubFetch(body => reply(isJudge(body) ? 'yes' : 'Rome'));
    const second = await grade(questions);
    assert.equal(bodies.length, 2, 'only b is asked again');
    assert.deepEqual(second.graded.map(l => [l.id, l.correct]), [['a', false], ['b', true]]);
    assert.equal(second.spent, 6 * 105, 'the failed attempt still counts');
    assert.ok(!/Paris|Rome/.test(readFileSync(join(dir, 'progress.jsonl'), 'utf8')), 'no model answers are kept');
});

test('empty and truncated answers are wrong without asking the judge', async () => {
    const bodies = stubFetch((_, call) => call === 1 ? reply('') : reply('Rome, bec', 'length'));
    const { graded } = await grade([question('a'), question('b')]);
    assert.equal(bodies.length, 2);
    assert.deepEqual(summarize(graded).unusable, { empty: 1, truncated: 1 });
    assert.equal(summarize(graded).accuracy, 0);
});

test('the token limit stops before a question that could pass it, and a later run continues', async () => {
    const questions = [question('a'), question('b')];
    stubFetch(body => reply(isJudge(body) ? 'yes' : 'Rome'));
    const { maximum } = projectTokens(run(), questions[0], recalledFor(questions).get('a'));
    const first = await grade(questions, { maxTotalTokens: maximum });
    assert.deepEqual([first.graded.length, first.errors.length, first.stopped], [1, 0, true]);
    const second = await grade(questions);
    assert.deepEqual([second.graded.length, second.stopped], [2, false]);
});

test('a line cut off by a crash is dropped', () => {
    const file = join(dir, 'cut.jsonl');
    writeFileSync(file, `${JSON.stringify({ id: 'a', correct: true, tokens: { prompt: 1, completion: 2 } })}\n`);
    appendFileSync(file, '{"id":"b","corr');
    const { graded, spent } = readProgress(file);
    assert.deepEqual([[...graded.keys()], spent], [['a'], 3]);
    assert.ok(readFileSync(file, 'utf8').endsWith('}\n'));
});

test('the interval is the Wilson interval', () => {
    assert.deepEqual(wilson(8, 10).map(v => +v.toFixed(3)), [0.49, 0.943]);
});
