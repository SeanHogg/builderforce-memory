// Run after pnpm build. Scores this memory by the rule agentmemory used on Mem0, Hindsight, LangGraph and
// others, so our figure can stand in their table (docs/memory-comparison.md): a question counts only when
// EVERY labeled source is in the first five results. Calls no language model.
//
// Their method: https://github.com/rohitg00/agentmemory/blob/HEAD/docs/benchmarks/2026-12-15-retrieval.md
//
// `normalize`, `coversAll`, `turnTime`, `loCoMoCases` and the input digest are adapted from agentmemory,
// scripts/benchmark-passages.ts. Copyright 2026 Rohit Ghumare. Apache-2.0: see licenses/Apache-2.0.txt.
// Changes: rewritten in JavaScript and fitted to this runner. Only for measuring; not in the npm packages.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { fromLongMemEval } from '../packages/memory/dist/eval/index.js';
import { DEFAULT_RECALL_RANKING } from '../packages/memory-mcp/dist/index.js';
import { datasetFile, groupByScope, openStore } from './data.bench.mjs';
import { createEndpointEmbedder } from './embedder.bench.mjs';
import { wilson } from './answers.bench.mjs';

const TOP = 5;
const ADVERSARIAL = 5;
/** Tuning uses the even groups only, so the odd ones can judge the result. */
const SPLITS = { all: () => true, dev: i => i % 2 === 0, test: i => i % 2 === 1 };
/** Their digest of the questions, turns and evidence. A match proves both runs had the same input. */
const LOCOMO_INPUT_SHA256 = '9f710ea4345813015ed84db1fba326e0984a05f95fd7b2b9d1576dae9d99af67';

const normalize = text => text.trim().replace(/\s+/gu, ' ');

/** Whether the retrieved texts hold every gold text in full. */
export function coversAll(texts, gold) {
    const context = normalize(texts.join('\n'));
    return gold.every(text => context.includes(normalize(text)));
}

/** "1:56 pm on 8 May, 2023", as UTC. */
function turnTime(date) {
    const [, hour, minute, period, day, month, year] = /^(\d+):(\d+) (am|pm) on (\d+) (\w+), (\d+)$/i.exec(date);
    const hours = Number(hour) % 12 + (period.toLowerCase() === 'pm' ? 12 : 0);
    return Date.parse(`${day} ${month} ${year} 00:00 UTC`) + (hours * 60 + Number(minute)) * 60_000;
}

/** Their LoCoMo cases, in the shape their digest is taken over: [conversation, sessions, questions]. */
export function loCoMoCases(samples) {
    return samples.map(({ sample_id, conversation, qa }) => {
        const turns = new Map();
        const sessions = Object.entries(conversation).flatMap(([key, rows]) => {
            if (!/^session_\d+$/.test(key) || !rows.length) return [];
            return [[key, rows.map(({ speaker, text, dia_id, blip_caption }) => {
                const content = `${speaker}: ${text}${blip_caption ? ` [shares an image: ${blip_caption}]` : ''}`;
                turns.set(dia_id, content);
                const role = speaker === conversation.speaker_a ? 'user' : 'assistant';
                return { content, role, timestamp: turnTime(conversation[`${key}_date_time`]) };
            })]];
        });
        const questions = qa.flatMap(({ question, category, evidence = [] }, i) => {
            const refs = [...new Set(evidence.flatMap(ids => ids.split(/[\s;,]+/).filter(Boolean)))];
            if (category === ADVERSARIAL || !refs.length || refs.some(id => !turns.has(id))) return [];
            return [[`${sample_id}:${i}`, question.trim(), refs.map(id => turns.get(id))]];
        });
        return [sample_id, sessions, questions];
    });
}

/** Per dataset, groups of questions that share one store. `found` decides a hit from the top entries. */
const DATASETS = {
    locomo(samples) {
        const cases = loCoMoCases(samples);
        const digest = createHash('sha256').update(JSON.stringify(cases)).digest('hex');
        if (digest !== LOCOMO_INPUT_SHA256) throw new Error(`The LoCoMo input differs from the published comparison: ${digest}`);
        return cases.map(([id, sessions, questions]) => {
            const docs = sessions.flatMap(([, messages]) => messages)
                .map(({ content, timestamp }, i) => ({ id: `${id}/${i}`, text: content, metadata: { timestamp } }));
            const askedAt = Math.max(...docs.map(doc => doc.metadata.timestamp));
            return { docs, questions: questions.map(([, query, gold]) => (
                { query, askedAt, found: entries => coversAll(entries.map(entry => entry.content), gold) })) };
        });
    },
    longmemeval(rows) {
        const { fixture } = fromLongMemEval(rows), docsByScope = groupByScope(fixture);
        return fixture.cases.map(({ query, askedAt, allowed, relevant }) => ({
            docs: docsByScope.get(allowed[0].id),
            questions: [{ query, askedAt, found: entries => {
                const keys = new Set(entries.map(entry => entry.key));
                return Object.keys(relevant).every(id => keys.has(id));
            } }],
        }));
    },
};

/** The share of the question groups (a LoCoMo conversation, a LongMemEval question) that `split` names. */
export function splitGroups(groups, split) {
    if (!Object.hasOwn(SPLITS, split)) throw new Error(`--split must be one of: ${Object.keys(SPLITS).join(', ')}`);
    return groups.filter((_, i) => SPLITS[split](i));
}

/** The MCP defaults, with the ranking options in `json` over them. */
function rankingFrom(json) {
    const options = JSON.parse(json);
    if (options === null || typeof options !== 'object' || Array.isArray(options)) throw new Error('--set must be a JSON object');
    return { ...DEFAULT_RECALL_RANKING, ...options };
}

async function measure(groups, runtime, ranking) {
    let hits = 0, total = 0;
    for (const { docs, questions } of groups) {
        await runtime?.warm([...docs.map(doc => doc.text), ...questions.map(({ query }) => query)]);
        const store = await openStore(docs);
        for (const { query, askedAt, found } of questions) {
            const result = await store.recallRanked(query, TOP, runtime, { ...ranking, now: askedAt });
            // The store falls back to keywords when an embedding fails, which would mislabel the score.
            if (runtime && result.method !== 'embedding') throw new Error(`Ranked by ${result.method}, not by embeddings`);
            hits += found(result.hits.map(({ entry }) => entry)) ? 1 : 0;
            total++;
        }
        store.close();
    }
    const percent = share => +(100 * share).toFixed(2);
    return { hits, total, percent: percent(hits / total), interval95: wilson(hits, total).map(percent) };
}

async function main() {
    const { values } = parseArgs({ options: {
        dataset: { type: 'string' }, download: { type: 'boolean' },
        split: { type: 'string', default: 'all' }, set: { type: 'string', default: '{}' },
        'embed-model': { type: 'string' }, 'embed-url': { type: 'string', default: 'http://localhost:11434/v1' },
    } });
    if (!Object.hasOwn(DATASETS, values.dataset ?? '')) throw new Error(`--dataset must be one of: ${Object.keys(DATASETS).join(', ')}`);
    const ranking = rankingFrom(values.set);
    const rows = JSON.parse(readFileSync(await datasetFile(values.dataset, values), 'utf8'));
    const model = values['embed-model'];
    const runtime = model && createEndpointEmbedder({ baseUrl: values['embed-url'], model, maxChars: 6000 });
    const groups = splitGroups(DATASETS[values.dataset](rows), values.split);
    console.log({
        dataset: values.dataset, split: values.split, ranking, top: TOP, embedder: model ?? 'none',
        ...await measure(groups, runtime, ranking),
    });
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
    await main().catch(error => { console.error(error.message); process.exitCode = 1; });
}
