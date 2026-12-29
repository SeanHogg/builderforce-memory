// Run after pnpm build. Retrieval benchmark over public conversation-memory datasets, through the real MemoryStore.
// These are retrieval scores. They are not comparable with published figures that grade an LLM's answers.
import { createHash } from 'node:crypto';
import { createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { compareRecallBaseline, fromLoCoMo, fromLongMemEval, runRecallBenchmark, toRecallBaseline } from '../packages/memory/dist/eval/index.js';
import { percentile } from '../packages/memory/dist/telemetry/index.js';
import { MemoryStore } from '../packages/memory/dist/memory/index.js';

const at = path => fileURLToPath(new URL(path, import.meta.url));
const { IDBFactory } = createRequire(at('../packages/memory/package.json'))('fake-indexeddb');

/** `limit` items spread evenly over the list; 0 keeps them all. */
const sample = (items, limit) => limit === 0 || limit >= items.length ? items
    : Array.from({ length: limit }, (_, i) => items[Math.floor(i * items.length / limit)]);

const DATASETS = {
    longmemeval: {
        url: 'https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json',
        // Sampled before conversion: every question brings its own haystack, so the whole set is large.
        load: (rows, limit) => fromLongMemEval(sample(rows, limit)),
    },
    locomo: {
        url: 'https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json',
        load: (samples, limit) => {
            const { fixture, ...counts } = fromLoCoMo(samples);
            return { fixture: { ...fixture, cases: sample(fixture.cases, limit) }, ...counts };
        },
    },
};

// The MCP server's ranking when these signals were added. Fixed here, so the comparison keeps its meaning.
const CURRENT = { importanceWeight: true, recencyHalfLifeDays: 90 };
const ENTITY = { entityWeight: 0.2 };
const TIME = { timeAware: true };
const TERMS = { contentTerms: true };
const RANKINGS = {
    current: CURRENT,
    '+entity': { ...CURRENT, ...ENTITY },
    '+time': { ...CURRENT, ...TIME },
    '+content-terms': { ...CURRENT, ...TERMS },
    // The two that pass alone, together: `all` also carries the entity arm, which does not.
    '+time +terms': { ...CURRENT, ...TIME, ...TERMS },
    all: { ...CURRENT, ...ENTITY, ...TIME, ...TERMS },
};
// Shown, never judged: what the recency decay costs. A matched period also switches the decay off,
// so part of what +time gains over `current` is the missing decay, not the period itself.
const NO_DECAY = { recencyHalfLifeDays: 0 };
const REFERENCES = {
    'current, no decay': { ...CURRENT, ...NO_DECAY },
    '+time, no decay': { ...RANKINGS['+time'], ...NO_DECAY },
    'all, no decay': { ...RANKINGS.all, ...NO_DECAY },
};

/** The rule a signal must pass to be on by default (docs/memory-comparison.md). */
const MAX_DROP = 0.005;
const MIN_GAIN = 0.01;
const MAX_LATENCY_RATIO = 1.5;
const LATENCY_CASES = 60;
const LATENCY_PASSES = 3;

function fail(message) {
    console.error(message);
    process.exit(2);
}

function options() {
    let values;
    try {
        ({ values } = parseArgs({ options: {
            dataset: { type: 'string' }, file: { type: 'string' }, download: { type: 'boolean' },
            limit: { type: 'string', default: '100' }, k: { type: 'string', default: '5' },
            'write-baseline': { type: 'boolean' }, check: { type: 'boolean' },
        } }));
    } catch (error) {
        fail(error.message);
    }
    const limit = Number(values.limit), k = Number(values.k);
    if (!Object.hasOwn(DATASETS, values.dataset ?? '')) fail(`--dataset must be one of: ${Object.keys(DATASETS).join(', ')}`);
    if (!Number.isInteger(limit) || limit < 0) fail('--limit must be a whole number, 0 for all');
    if (!Number.isInteger(k) || k < 1) fail('--k must be a positive whole number');
    return { ...values, limit, k };
}

async function download(url, file) {
    const response = await fetch(url);
    if (!response.ok) fail(`Download failed: HTTP ${response.status} from ${url}`);
    const hash = createHash('sha256');
    await pipeline(
        Readable.fromWeb(response.body),
        new Transform({ transform(chunk, _, done) { hash.update(chunk); done(null, chunk); } }),
        createWriteStream(`${file}.tmp`),
    );
    renameSync(`${file}.tmp`, file);
    console.log(`Downloaded ${url}\nsha256 ${hash.digest('hex')}`);
}

async function openStore(docs) {
    const store = new MemoryStore({ idbFactory: new IDBFactory() });
    await store.importAll(docs.map(({ id, text, metadata }, i) => (
        { key: id, content: text, timestamp: metadata?.timestamp ?? 0, seq: i + 1 })), 'overwrite');
    return store;
}

const groupByScope = fixture => Map.groupBy(fixture.corpus, doc => doc.scope.id);

/** A system that ranks through a store holding only the case's scope, as a real host would. */
function storeSystem(name, ranking, fixture, k, runtime) {
    const docsByScope = groupByScope(fixture);
    let store, loaded;
    return {
        name,
        versions: { ranker: name, embedder: runtime ? 'BUILDERFORCE_MEMORY_MODEL' : 'none' },
        async prepare(c) {
            const scope = c.allowed[0].id;
            if (scope === loaded) return;
            store?.close();
            store = await openStore(docsByScope.get(scope));
            loaded = scope;
        },
        async run(c) {
            const { hits } = await store.recallRanked(c.query, k, runtime, { ...ranking, now: c.askedAt });
            return hits.map(({ entry, score }) => ({ id: entry.key, score }));
        },
    };
}

async function systemsFor(fixture, k) {
    const systems = Object.entries({ ...RANKINGS, ...REFERENCES }).map(([name, ranking]) => storeSystem(name, ranking, fixture, k));
    if (!process.env.BUILDERFORCE_MEMORY_MODEL) return systems;
    const { createRecallEmbedder } = await import('../packages/memory-mcp/dist/embedding/index.js');
    const runtime = await createRecallEmbedder({ memoryFile: '' });
    if (!runtime) fail('BUILDERFORCE_MEMORY_MODEL is set, but the model did not load');
    return [...systems, ...['current', 'all'].map(name => storeSystem(`${name} (embedding)`, RANKINGS[name], fixture, k, runtime))];
}

/**
 * p50 and p95 per ranking, timed on one shared store with the rankings interleaved and their order
 * rotated. The benchmark runs whole systems one after another, which favours or punishes the first.
 */
async function measureLatency(fixture, rankings, k) {
    const names = Object.keys(rankings);
    const samples = Object.fromEntries(names.map(name => [name, []]));
    const docsByScope = groupByScope(fixture);
    for (const [turn, c] of sample(fixture.cases, LATENCY_CASES).entries()) {
        const store = await openStore(docsByScope.get(c.allowed[0].id));
        const times = Object.fromEntries(names.map(name => [name, []]));
        for (let pass = 0; pass < LATENCY_PASSES; pass++) {
            for (let i = 0; i < names.length; i++) {
                const name = names[(i + turn + pass) % names.length];
                const start = performance.now();
                await store.recallRanked(c.query, k, undefined, { ...rankings[name], now: c.askedAt });
                times[name].push(performance.now() - start);
            }
        }
        store.close();
        for (const name of names) samples[name].push(percentile(times[name], 0.5));
    }
    return Object.fromEntries(names.map(name => [name, { p50: percentile(samples[name], 0.5), p95: percentile(samples[name], 0.95) }]));
}

const mean = values => values.reduce((a, b) => a + b, 0) / values.length;

function print(report, fixture, latency) {
    const rows = Object.entries(report.systems);
    console.table(Object.fromEntries(rows.map(([name, m]) => [name, {
        [`recall@${report.k}`]: +m.recallAtK.toFixed(4), [`nDCG@${report.k}`]: +m.ndcgAtK.toFixed(4), MRR: +m.mrr.toFixed(4),
        'p50 ms': latency[name]?.p50.toFixed(1), 'p95 ms': latency[name]?.p95.toFixed(1), tokens: Math.round(m.meanContextTokens),
    }])));
    const casesByTag = Map.groupBy(fixture.cases, c => c.tags[0]);
    console.log(`recall@${report.k} by question type`);
    console.table(Object.fromEntries([...casesByTag].sort(([a], [b]) => a < b ? -1 : 1).map(([tag, cases]) => {
        const ids = new Set(cases.map(c => c.id));
        return [tag, { cases: ids.size, ...Object.fromEntries(rows.map(([name, m]) =>
            [name, +mean(m.cases.filter(c => ids.has(c.caseId)).map(c => c.recallAtK)).toFixed(4)])) }];
    })));
}

/** Each signal against `current` on this dataset. A gain is needed on one dataset only; the other two on both. */
function verdicts({ systems }, latency) {
    const base = systems.current;
    return Object.fromEntries(Object.keys(RANKINGS).filter(name => name !== 'current').map(name => {
        const m = systems[name];
        const deltas = [m.recallAtK - base.recallAtK, m.ndcgAtK - base.ndcgAtK];
        const ratio = latency[name].p95 / latency.current.p95;
        return [name, {
            'no drop': deltas.every(d => d >= -MAX_DROP), gain: deltas.some(d => d >= MIN_GAIN),
            'latency ratio': +ratio.toFixed(2), 'latency ok': ratio <= MAX_LATENCY_RATIO,
        }];
    }));
}

const opts = options();
const { url, load } = DATASETS[opts.dataset];
const file = opts.file ?? join(at('../.bench-data/'), `${opts.dataset}.json`);
if (opts.download && !opts.file && !existsSync(file)) {
    mkdirSync(at('../.bench-data/'), { recursive: true });
    await download(url, file);
}
if (!existsSync(file)) fail(`${file} not found. Pass --download, or --file with a local copy.`);

const { fixture, skipped, undated } = load(JSON.parse(readFileSync(file, 'utf8')), opts.limit);
console.log({ dataset: opts.dataset, questions: fixture.cases.length, documents: fixture.corpus.length, skipped, undated });
const report = await runRecallBenchmark(fixture, await systemsFor(fixture, opts.k), { k: opts.k });
const latency = await measureLatency(fixture, { ...RANKINGS, ...REFERENCES }, opts.k);
print(report, fixture, latency);
console.log('Default-on rule, against current');
console.table(verdicts(report, latency));
if (!report.passed) {
    console.error(report.failures.join('\n'));
    process.exitCode = 1;
}

const baselineFile = at(`./baselines/recall-${opts.dataset}.json`);
if (opts.check) {
    if (!existsSync(baselineFile)) fail(`No baseline at ${baselineFile}. Create it with --write-baseline.`);
    const verdict = compareRecallBaseline(report, JSON.parse(readFileSync(baselineFile, 'utf8')));
    console.log('Baseline check', verdict);
    if (!verdict.passed) process.exitCode = 1;
} else if (opts['write-baseline'] && report.passed) {
    mkdirSync(at('./baselines/'), { recursive: true });
    writeFileSync(baselineFile, `${JSON.stringify(toRecallBaseline(report), null, 2)}\n`);
    console.log(`Wrote ${baselineFile}`);
}
