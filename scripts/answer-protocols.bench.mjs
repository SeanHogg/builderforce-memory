// How a graded run asks and judges. One entry per published setup, so a score is only ever set beside
// figures measured the same way. Pure functions: no file or network access.
//
// The `official` prompts are from LongMemEval (https://github.com/xiaowu0162/LongMemEval),
// src/generation/run_generation.py and src/evaluation/evaluate_qa.py.
// Copyright (c) 2024 Di Wu. MIT License: see licenses/LongMemEval-LICENSE.txt.
// See also ../NOTICE.md.
//
// The long `mem0` prompts are not copied: they are read as text from a pinned commit of
// https://github.com/mem0ai/memory-benchmarks. That code is never run. Two short strings, the memory layout,
// `yesNoVerdict` and the answer-tag stripping are adapted from it. Copyright 2025 Mem0.ai.
// Apache-2.0: see licenses/Apache-2.0.txt. Changes: rewritten in JavaScript and fitted to this runner.
// Only for measuring; not in the npm packages.

/** Raise this when a request or a verdict changes meaning: it keeps saved progress from mixing two setups. */
export const PROTOCOL_VERSION = '1';

/** Output limit for a model that spends output tokens on hidden reasoning; also Mem0's limit for every model. */
const REASONING_OUTPUT_TOKENS = 4096;
const OFFICIAL_ANSWER_TOKENS = 800;
const OFFICIAL_JUDGE_TOKENS = 10;
const MEM0_COMMIT = '4b61c5d31b9c668a12b4f5e78064248a02c82d2b';

/** OpenAI models that reject `max_tokens` and any temperature but their own. */
const usesCompletionLimit = model => /(^|\/)(gpt-5|o\d)/.test(model);
const reasons = model => usesCompletionLimit(model) || /(^|\/)(gpt-oss|nemotron-3)/.test(model);

function sampling(model, outputTokens) {
    const limit = reasons(model) ? REASONING_OUTPUT_TOKENS : outputTokens;
    return usesCompletionLimit(model)
        ? { extra: { max_completion_tokens: limit } }
        : { maxTokens: limit, temperature: 0 };
}

/** The most output tokens a request may use. */
export const outputLimit = request => request.maxTokens ?? request.extra.max_completion_tokens;

/** Fills a Python format string in one pass, so braces inside a value are left alone. */
export function fill(template, values) {
    return template.replace(/\{\{|\}\}|\{(\w+)\}/g, (match, name) => {
        if (match === '{{') return '{';
        if (match === '}}') return '}';
        if (!Object.hasOwn(values, name)) throw new Error(`No value for the placeholder {${name}}`);
        return String(values[name]);
    });
}

/** A module-level string constant of a Python file, read as text. */
export function pythonString(source, name) {
    const match = new RegExp(`^${name} = (?:"""([\\s\\S]*?)"""|"([^"\\n]*)")`, 'm').exec(source);
    const text = match?.[1] ?? match?.[2];
    if (text === undefined) throw new Error(`${name} not found in the prompt file`);
    if (text.includes('\\')) throw new Error(`${name} contains an escape sequence, which is not supported`);
    return text;
}

const part = (time, options) => new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', ...options }).format(time);
const pad = number => String(number).padStart(2, '0');

/** "2023/05/30 (Tue) 23:40", as LongMemEval writes its dates. */
export function longMemEvalDate(time) {
    const d = new Date(time);
    return `${d.getUTCFullYear()}/${pad(d.getUTCMonth() + 1)}/${pad(d.getUTCDate())} (${part(d, { weekday: 'short' })}) ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}

/** "1:56 pm on 8 May, 2023", as LoCoMo writes its dates. */
export function loCoMoDate(time) {
    const d = new Date(time), hour = d.getUTCHours();
    return `${hour % 12 || 12}:${pad(d.getUTCMinutes())} ${hour < 12 ? 'am' : 'pm'} on ${d.getUTCDate()} ${part(d, { month: 'long' })}, ${d.getUTCFullYear()}`;
}

/** "Tuesday, May 30, 2023", as Mem0 shows dates to the model. */
const longDate = time => part(time, { weekday: 'long', year: 'numeric', month: 'long', day: '2-digit' });

const dateOr = (format, time, missing) => time === undefined ? missing : format(time);
const user = content => ({ role: 'user', content });

const OFFICIAL_ANSWER = 'I will give you several history chats between you and a user. Please answer the question based on the relevant chat history. Answer the question step by step: first extract all the relevant information, and then reason over the information to get the answer.\n\n\nHistory Chats:\n\n{history}\n\nCurrent Date: {date}\nQuestion: {question}\nAnswer (step by step):';
const JUDGE_BASE = 'I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no.';
const JUDGE_STRICT = `${JUDGE_BASE} If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. `;
const JUDGE_END = '\n\nQuestion: {question}\n\nCorrect Answer: {answer}\n\nModel Response: {response}\n\nIs the model response correct? Answer yes or no only.';
const JUDGE_FACT = JUDGE_STRICT + JUDGE_END;
const OFFICIAL_JUDGES = {
    'single-session-user': JUDGE_FACT,
    'single-session-assistant': JUDGE_FACT,
    'multi-session': JUDGE_FACT,
    'temporal-reasoning': `${JUDGE_STRICT}In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. ${JUDGE_END}`,
    'knowledge-update': `${JUDGE_BASE} If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.${JUDGE_END}`,
    'single-session-preference': "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {question}\n\nRubric: {answer}\n\nModel Response: {response}\n\nIs the model response correct? Answer yes or no only.",
};
const OFFICIAL_ABSTENTION_JUDGE = 'I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {question}\n\nExplanation: {answer}\n\nModel Response: {response}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only.';

/** Both upstream scripts judge a cut-off answer; this runner does not. */
const CUT_OFF_DEVIATION = 'An answer cut off at the output limit counts as wrong without being judged.';

const official = {
    datasets: ['longmemeval'],
    defaultModel: 'gpt-4o-2024-08-06',
    promptSource: () => undefined,
    readPrompts: () => undefined,
    includes: () => true,
    answerRequest({ question, memories, model }) {
        const history = memories.map(({ text, timestamp }, i) =>
            `\n### Session ${i + 1}:\nSession Date: ${dateOr(longMemEvalDate, timestamp, 'unknown')}\nSession Content:\n\n\n${text}\n`).join('');
        const date = dateOr(longMemEvalDate, question.askedAt, 'unknown');
        return { model, messages: [user(fill(OFFICIAL_ANSWER, { history, date, question: question.text }))], ...sampling(model, OFFICIAL_ANSWER_TOKENS) };
    },
    parseAnswer: text => text.trim(),
    judgeRequest({ question, response, model }) {
        const template = question.abstains ? OFFICIAL_ABSTENTION_JUDGE : OFFICIAL_JUDGES[question.type];
        if (!template) throw new Error(`No official judge prompt for the question type ${question.type}`);
        const content = fill(template, { question: question.text, answer: question.gold, response });
        return { model, messages: [user(content)], ...sampling(model, OFFICIAL_JUDGE_TOKENS) };
    },
    /** True or false; null when the judge gave no verdict, which is a failed call and not a wrong answer. */
    parseVerdict: text => text.trim() ? text.toLowerCase().includes('yes') : null,
    deviations: ({ answerModel, judgeModel }) => [
        'Sessions are shown as the memory stores them ("role: text" lines), not as JSON.',
        CUT_OFF_DEVIATION,
        ...[['answer', answerModel, OFFICIAL_ANSWER_TOKENS], ['judge', judgeModel, OFFICIAL_JUDGE_TOKENS]]
            .filter(([, model]) => reasons(model))
            .map(([role, , tokens]) => `The ${role} limit is ${REASONING_OUTPUT_TOKENS} tokens instead of ${tokens}, because the model reasons first.`),
    ],
};

const LOCOMO_ADVERSARIAL = 5;
const LOCOMO_OPEN_DOMAIN = 3;

/** The last yes or no after the judge's reasoning. */
function yesNoVerdict(text) {
    const region = text.split(/<\/judge_thinking>|<\/thinking>/i).at(-1).trim().toLowerCase();
    const lines = region.split('\n').map(line => line.trim());
    const verdict = lines.findLast(line => line === 'yes' || line === 'no') ?? region.match(/\b(yes|no)\b/g)?.at(-1);
    return verdict === undefined ? null : verdict === 'yes';
}

/** The label of a JSON verdict, which some models wrap in `final`. */
function jsonVerdict(text) {
    try {
        const reply = JSON.parse(text);
        const { label } = typeof reply.final === 'string' ? JSON.parse(reply.final) : reply.final ?? reply;
        return typeof label === 'string' ? label.toUpperCase() === 'CORRECT' : null;
    } catch {
        // error-logging: null is the documented "no verdict", which the runner reports as a failed question.
        return null;
    }
}

const NO_MEMORIES = '(No relevant memories found)';

const MEM0_DATASETS = {
    longmemeval: {
        sha256: 'ba8cf60d26f1390ecbef0f07b3e950556fe3bc5a37ba4b5343f28217f18c144f',
        readPrompts: source => ({ answer: pythonString(source, 'ANSWER_GENERATION_PROMPT'), judge: pythonString(source, 'JUDGE_PROMPT') }),
        /** Memories under one heading per day. */
        memories(memories) {
            let day;
            return memories.flatMap(({ text, timestamp }) => {
                const date = dateOr(longDate, timestamp, undefined);
                const heading = date && date !== day ? [`\n--- ${date} ---`] : [];
                day = date ?? day;
                return [...heading, `- ${text}`];
            }).join('\n').trim();
        },
        dates: askedAt => ({ question_date: dateOr(longDate, askedAt, '') }),
        judgeExtra: {},
        parseVerdict: yesNoVerdict,
    },
    locomo: {
        sha256: '8ebac1ef60e9ab5caf99079fdaac038b85472e81491ed35e2d2655f3927c76c2',
        readPrompts: source => ({
            answer: pythonString(source, 'ANSWER_GENERATION_PROMPT'),
            judgeSystem: pythonString(source, 'JUDGE_SYSTEM_PROMPT'),
            // Formatted twice upstream: first without evidence, their default, then with the question.
            judge: fill(pythonString(source, '_JUDGE_TEMPLATE'), { evidence_section: '', evidence_rule: '', evidence_wrong_clause: '' }),
        }),
        memories: memories => ['The following memories are presented in chronological order (oldest to newest).', '',
            ...memories.map(({ text, timestamp }) => `(${dateOr(longDate, timestamp, 'unknown date')}) ${text}`)].join('\n'),
        dates: askedAt => ({ reference_date: dateOr(loCoMoDate, askedAt, '2023') }),
        judgeExtra: { response_format: { type: 'json_object' } },
        parseVerdict: jsonVerdict,
    },
};

const mem0 = {
    datasets: Object.keys(MEM0_DATASETS),
    defaultModel: 'gpt-5',
    promptSource: dataset => ({
        url: `https://raw.githubusercontent.com/mem0ai/memory-benchmarks/${MEM0_COMMIT}/benchmarks/${dataset}/prompts.py`,
        sha256: MEM0_DATASETS[dataset].sha256,
    }),
    readPrompts: (dataset, source) => MEM0_DATASETS[dataset].readPrompts(source),
    includes: question => question.category !== LOCOMO_ADVERSARIAL,
    answerRequest({ question, memories, model, prompts }) {
        const setup = MEM0_DATASETS[question.dataset];
        const content = fill(prompts.answer, {
            memories: memories.length ? setup.memories(memories) : NO_MEMORIES,
            question: question.text,
            ...setup.dates(question.askedAt),
        });
        return { model, messages: [user(content)], ...sampling(model, REASONING_OUTPUT_TOKENS) };
    },
    parseAnswer: text => text.replace(/[<[]mem_thinking[>\]][\s\S]*?[<[]\/mem_thinking[>\]]/g, '').split('ANSWER:').at(-1).trim(),
    judgeRequest({ question, response, model, prompts }) {
        const answer = question.category === LOCOMO_OPEN_DOMAIN ? question.gold.split(';')[0].trim() : question.gold;
        const content = fill(prompts.judge, { question: question.text, answer, response });
        const limits = sampling(model, REASONING_OUTPUT_TOKENS);
        return {
            model,
            messages: [...(prompts.judgeSystem ? [{ role: 'system', content: prompts.judgeSystem }] : []), user(content)],
            ...limits,
            extra: { ...limits.extra, ...MEM0_DATASETS[question.dataset].judgeExtra },
        };
    },
    parseVerdict: (text, dataset) => MEM0_DATASETS[dataset].parseVerdict(text),
    deviations: () => ['Memories are whole stored sessions or turns, not facts extracted by a model.', CUT_OFF_DEVIATION],
};

/** @type {Readonly<Record<string, typeof official | typeof mem0>>} */
export const PROTOCOLS = Object.freeze({ official, mem0 });
