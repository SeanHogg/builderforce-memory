// Run after pnpm build. Answer accuracy on public conversation-memory datasets: recall through the real
// MemoryStore, an answer from a model, and a verdict from a judge model. Compare a score only with one
// measured by the same protocol and models (docs/memory-benchmarks.md).
//
// Credentials come from the environment only: OPENAI_API_KEY, and BENCH_BASE_URL for another endpoint.
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { fromLoCoMo, fromLongMemEval } from '../packages/memory/dist/eval/index.js';
import { mapWithConcurrency } from '../packages/memory/dist/ingest/index.js';
import { estimateTokens } from '../packages/memory/dist/tokens/index.js';
import { chatComplete, ChatCompletionError, readUsageFields } from '../packages/memory/dist/wire/index.js';
import { DEFAULT_RECALL_RANKING } from '../packages/memory-mcp/dist/index.js';
import { outputLimit, PROTOCOL_VERSION, PROTOCOLS } from './answer-protocols.bench.mjs';
import { BASELINES_DIR, DATA_DIR, DATASET_SOURCES, datasetFile, download, groupByScope, openStore, sample, sha256Of } from './data.bench.mjs';

const OPENAI_URL = 'https://api.openai.com/v1';
const MAX_ATTEMPTS = 5;
const FIRST_RETRY_MS = 1_000;
const REQUEST_TIMEOUT_MS = 300_000;
const LOCOMO_TYPES = { 1: 'multi-hop', 2: 'temporal', 3: 'open-domain', 4: 'single-hop', 5: 'adversarial' };

/** `k` was fixed before any run: at 50 sessions a LongMemEval question would get nearly its whole history. */
const DATASETS = {
    longmemeval: {
        k: 10,
        toFixture: rows => fromLongMemEval(rows, { allQuestions: true }).fixture,
        labels: rows => rows.map(row => [row.question_id, {
            type: row.question_type, gold: String(row.answer), abstains: row.question_id.includes('_abs'),
        }]),
    },
    locomo: {
        k: 50,
        toFixture: samples => fromLoCoMo(samples, { allQuestions: true }).fixture,
        labels: samples => samples.flatMap(({ sample_id, qa }) => qa.map((item, i) => [`${sample_id}/q${i}`, {
            type: LOCOMO_TYPES[item.category], category: item.category, gold: String(item.answer),
        }])),
    },
};

/** The fixture, and the questions the protocol grades with their gold answers. */
export function loadQuestions(dataset, protocol, rows) {
    const { toFixture, labels } = DATASETS[dataset];
    const fixture = toFixture(rows), byId = new Map(labels(rows));
    const questions = fixture.cases.map(({ id, query, askedAt, allowed }) => (
        { id, dataset, text: query, askedAt, scope: allowed[0].id, ...byId.get(id) }));
    return { fixture, questions: questions.filter(protocol.includes) };
}

/** What the memory recalls for each question, oldest first. Opens each scope's store once. */
export async function recallMemories(fixture, questions, k, ranking) {
    const docsByScope = groupByScope(fixture), recalled = new Map();
    for (const [scope, asked] of Map.groupBy(questions, question => question.scope)) {
        const docs = docsByScope.get(scope), store = await openStore(docs);
        const byId = new Map(docs.map(doc => [doc.id, doc]));
        for (const { id, text, askedAt } of asked) {
            const { hits } = await store.recallRanked(text, k, undefined, { ...ranking, now: askedAt });
            recalled.set(id, hits.map(({ entry }) => ({ text: entry.content, timestamp: byId.get(entry.key).metadata?.timestamp }))
                .sort((a, b) => (a.timestamp ?? 0) - (b.timestamp ?? 0)));
        }
        store.close();
    }
    return recalled;
}

const requestTokens = request => estimateTokens(request.messages.map(message => message.content).join('\n'));

/** The most tokens one question can use: both prompts, and both replies at their limits. */
export function projectTokens(run, question, memories) {
    const answer = run.protocol.answerRequest({ question, memories, model: run.answerModel, prompts: run.prompts });
    const judge = run.protocol.judgeRequest({ question, response: '', model: run.judgeModel, prompts: run.prompts });
    return {
        prompt: requestTokens(answer) + requestTokens(judge),
        // The judge also reads the answer.
        maximum: requestTokens(answer) + requestTokens(judge) + 2 * outputLimit(answer) + outputLimit(judge),
    };
}

/** A 2xx reply with no completion in it: a body cut off midway, or an error a gateway sent as a success. */
class NoCompletionError extends Error {}

/** An outage or a rate limit, as opposed to a request the server refuses. */
const isTransient = error => error instanceof ChatCompletionError
    ? error.status === 429 || error.status >= 500
    : error instanceof NoCompletionError || error instanceof TypeError || error.name === 'TimeoutError';

async function completeWithRetry(client, request, sleep) {
    for (let attempt = 1; ; attempt++) {
        try {
            const reply = await chatComplete(client, request);
            // chatComplete reads such a body as empty text, which would be graded as a wrong answer.
            if (!reply.hasTextContent && !reply.finishReason) throw new NoCompletionError('The server sent no completion');
            return reply;
        } catch (error) {
            if (attempt === MAX_ATTEMPTS || !isTransient(error)) throw error;
            await sleep(FIRST_RETRY_MS * 2 ** (attempt - 1));
        }
    }
}

/** Counts what a reply used, by its own report or else by estimate. */
function countUsage(used, request, reply) {
    const { promptTokens, completionTokens } = readUsageFields(reply.usage);
    used.prompt += promptTokens ?? requestTokens(request);
    used.completion += completionTokens ?? estimateTokens(reply.content);
}

/** Answers and judges one question. `used` is filled as calls finish, so a failure keeps its cost. */
async function gradeQuestion(run, question, memories, used) {
    const { protocol, prompts, client, sleep } = run;
    const ask = async request => {
        const reply = await completeWithRetry(client, request, sleep);
        countUsage(used, request, reply);
        return reply;
    };
    const reply = await ask(protocol.answerRequest({ question, memories, model: run.answerModel, prompts }));
    const response = protocol.parseAnswer(reply.content);
    const base = { id: question.id, type: question.type, contextTokens: estimateTokens(memories.map(m => m.text).join('\n')) };
    if (reply.finishReason === 'length') return { ...base, correct: false, unusable: 'truncated' };
    if (!response) return { ...base, correct: false, unusable: 'empty' };
    const verdict = await ask(protocol.judgeRequest({ question, response, model: run.judgeModel, prompts }));
    const correct = protocol.parseVerdict(verdict.content, question.dataset);
    if (correct === null) throw new Error('The judge gave no verdict');
    return { ...base, correct };
}

/** Finished questions and all tokens spent so far. A line cut off by a crash is dropped. */
export function readProgress(file) {
    if (!existsSync(file)) return { graded: new Map(), spent: 0 };
    const text = readFileSync(file, 'utf8');
    const whole = text.slice(0, text.lastIndexOf('\n') + 1);
    if (whole !== text) {
        console.warn(`Dropped an unfinished last line from ${file}`);
        writeFileSync(file, whole);
    }
    const lines = whole.split('\n').filter(Boolean).map(line => JSON.parse(line));
    return {
        graded: new Map(lines.filter(line => !line.error).map(line => [line.id, line])),
        spent: lines.reduce((sum, { tokens }) => sum + tokens.prompt + tokens.completion, 0),
    };
}

/**
 * Grades every question not in the progress file and appends each as it finishes. Starts none that could
 * pass `maxTotalTokens`, which counts earlier runs of the same setup too. A question that fails is
 * reported in `errors`, never as a wrong answer.
 */
export async function gradeAll(run, questions, recalled) {
    const { graded, spent: before } = readProgress(run.progressFile);
    const errors = [];
    let spent = before, reserved = 0, stopped = false;
    await mapWithConcurrency(questions.filter(({ id }) => !graded.has(id)), run.concurrency, async question => {
        const memories = recalled.get(question.id);
        const { maximum } = projectTokens(run, question, memories);
        stopped ||= spent + reserved + maximum > run.maxTotalTokens;
        if (stopped) return;
        reserved += maximum;
        const tokens = { prompt: 0, completion: 0 };
        let line;
        try {
            line = { ...await gradeQuestion(run, question, memories, tokens), tokens };
            graded.set(question.id, line);
        } catch (error) {
            line = { id: question.id, error: error.message, tokens };
            errors.push(line);
        }
        reserved -= maximum;
        spent += tokens.prompt + tokens.completion;
        appendFileSync(run.progressFile, `${JSON.stringify(line)}\n`);
    });
    return { graded: questions.flatMap(({ id }) => graded.get(id) ?? []), errors, spent, stopped };
}

const Z_95 = 1.959964;

/** The 95% Wilson score interval of `correct` out of `total`. */
export function wilson(correct, total) {
    const p = correct / total, z2 = Z_95 ** 2, scale = 1 + z2 / total;
    const centre = (p + z2 / (2 * total)) / scale;
    const half = Z_95 * Math.sqrt(p * (1 - p) / total + z2 / (4 * total ** 2)) / scale;
    return [centre - half, centre + half];
}

const round = value => +value.toFixed(4);

function accuracy(lines) {
    const correct = lines.filter(line => line.correct).length;
    return { questions: lines.length, correct, accuracy: round(correct / lines.length) };
}

export function summarize(lines) {
    const total = accuracy(lines);
    const sum = pick => lines.reduce((all, line) => all + pick(line), 0);
    return {
        ...total,
        interval95: wilson(total.correct, total.questions).map(round),
        unusable: { empty: lines.filter(l => l.unusable === 'empty').length, truncated: lines.filter(l => l.unusable === 'truncated').length },
        byType: Object.fromEntries([...Map.groupBy(lines, line => line.type)].sort(([a], [b]) => a < b ? -1 : 1)
            .map(([type, group]) => [type, accuracy(group)])),
        meanContextTokens: Math.round(sum(line => line.contextTokens) / lines.length),
        tokens: { prompt: sum(line => line.tokens.prompt), completion: sum(line => line.tokens.completion) },
    };
}

function fail(message) {
    console.error(message);
    process.exit(2);
}

function wholeNumber(values, name, minimum) {
    const value = Number(values[name]);
    if (!Number.isInteger(value) || value < minimum) fail(`--${name} must be a whole number of at least ${minimum}`);
    return value;
}

function options() {
    let values;
    try {
        ({ values } = parseArgs({ options: {
            dataset: { type: 'string' }, protocol: { type: 'string' }, 'answer-model': { type: 'string' }, 'judge-model': { type: 'string' },
            k: { type: 'string' }, limit: { type: 'string', default: '0' }, concurrency: { type: 'string', default: '4' },
            'max-total-tokens': { type: 'string' }, estimate: { type: 'boolean' }, download: { type: 'boolean' }, 'write-result': { type: 'boolean' },
        } }));
    } catch (error) {
        fail(error.message);
    }
    const { dataset, protocol: name, estimate = false } = values;
    if (!Object.hasOwn(DATASETS, dataset ?? '')) fail(`--dataset must be one of: ${Object.keys(DATASETS).join(', ')}`);
    if (!Object.hasOwn(PROTOCOLS, name ?? '')) fail(`--protocol must be one of: ${Object.keys(PROTOCOLS).join(', ')}`);
    const protocol = PROTOCOLS[name];
    if (!protocol.datasets.includes(dataset)) fail(`The ${name} protocol grades only: ${protocol.datasets.join(', ')}`);
    if (!estimate && !values['max-total-tokens']) fail('--max-total-tokens is required, because this run is billed. Use --estimate to project it.');
    if (!estimate && !process.env.OPENAI_API_KEY && !process.env.BENCH_BASE_URL) fail('Set OPENAI_API_KEY, or BENCH_BASE_URL for an endpoint that needs no key.');
    const limit = wholeNumber(values, 'limit', 0);
    if (limit && values['write-result']) fail('--write-result needs every question: drop --limit');
    const answerModel = values['answer-model'] ?? protocol.defaultModel;
    return {
        dataset, protocolName: name, protocol, estimate, limit, answerModel, judgeModel: values['judge-model'] ?? answerModel,
        k: values.k === undefined ? DATASETS[dataset].k : wholeNumber(values, 'k', 1),
        concurrency: wholeNumber(values, 'concurrency', 1),
        maxTotalTokens: estimate ? 0 : wholeNumber(values, 'max-total-tokens', 1),
        download: values.download, writeResult: values['write-result'],
    };
}

/** The protocol's prompts, from its pinned file when it does not carry them itself. */
async function loadPrompts({ dataset, protocol, protocolName, download: allowed }) {
    const source = protocol.promptSource(dataset);
    if (!source) return undefined;
    const file = join(DATA_DIR, `${protocolName}-${dataset}-prompts-${source.sha256.slice(0, 12)}.txt`);
    if (!existsSync(file)) {
        if (!allowed) throw new Error(`${file} not found. Pass --download.`);
        await download(source.url, file, source.sha256);
    }
    return protocol.readPrompts(dataset, readFileSync(file, 'utf8'));
}

function printEstimate(run, questions, recalled) {
    const projected = questions.map(question => projectTokens(run, question, recalled.get(question.id)));
    const total = key => projected.reduce((sum, tokens) => sum + tokens[key], 0);
    console.log('Projected tokens; no model was called', {
        promptTokens: total('prompt'), maximumTokens: total('maximum'), meanPromptTokens: Math.round(total('prompt') / questions.length),
    });
}

async function main() {
    const opts = options();
    const file = await datasetFile(opts.dataset, opts);
    const datasetHash = await sha256Of(file);
    if (datasetHash !== DATASET_SOURCES[opts.dataset].sha256) throw new Error(`${file} is not the published dataset: SHA-256 ${datasetHash}`);
    const prompts = await loadPrompts(opts);
    const { fixture, questions: all } = loadQuestions(opts.dataset, opts.protocol, JSON.parse(readFileSync(file, 'utf8')));
    const questions = sample(all, opts.limit);
    const settings = {
        dataset: opts.dataset, datasetSha256: datasetHash, protocol: opts.protocolName, protocolVersion: PROTOCOL_VERSION,
        answerModel: opts.answerModel, judgeModel: opts.judgeModel, k: opts.k, ranking: DEFAULT_RECALL_RANKING, embedder: 'none',
    };
    const baseUrl = process.env.BENCH_BASE_URL ?? OPENAI_URL;
    // The endpoint is part of the key, so a trial against a stand-in server never counts towards a real run.
    const key = createHash('sha256').update(JSON.stringify({ ...settings, baseUrl })).digest('hex').slice(0, 16);
    const run = {
        ...opts, prompts, sleep: delay, progressFile: join(DATA_DIR, `answers-${key}.jsonl`),
        client: { baseUrl, apiKey: process.env.OPENAI_API_KEY ?? 'none', timeoutMs: REQUEST_TIMEOUT_MS },
    };
    console.log({ ...settings, questions: questions.length, of: all.length });
    const recalled = await recallMemories(fixture, questions, opts.k, DEFAULT_RECALL_RANKING);
    if (opts.estimate) return printEstimate(run, questions, recalled);

    mkdirSync(DATA_DIR, { recursive: true });
    const { graded, errors, spent, stopped } = await gradeAll(run, questions, recalled);
    if (graded.length) console.log(summarize(graded));
    console.log({ finished: graded.length, failed: errors.length, tokensSpent: spent });
    if (graded.length < questions.length) {
        for (const { id, error } of errors) console.error(`${id}: ${error}`);
        console.error(`Incomplete${stopped ? ': stopped at --max-total-tokens' : ''}. Run the same command again to continue from ${run.progressFile}.`);
        process.exitCode = 1;
        return;
    }
    if (!opts.writeResult) return;
    const slug = opts.answerModel.replace(/[^\w.-]+/g, '-');
    const resultFile = join(BASELINES_DIR, `answers-${opts.dataset}-${opts.protocolName}-${slug}.json`);
    writeFileSync(resultFile, `${JSON.stringify({
        settings, deviations: opts.protocol.deviations(opts), ...summarize(graded),
        verdicts: Object.fromEntries(graded.map(({ id, correct }) => [id, correct])),
    }, null, 2)}\n`);
    console.log(`Wrote ${resultFile}`);
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) await main().catch(error => fail(error.message));
