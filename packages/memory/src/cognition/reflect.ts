/** cognition/reflect.ts — answer a question from memory, and from nothing else. */

import type { TransformerBridge } from '../bridges/TransformerBridge.js';
import { NO_EVIDENCE_ANSWER } from '../rag/index.js';
import type { EvermindCognition } from './EvermindCognition.js';
import { buildRecallContext, type RecalledFact } from './sanitize.js';

export interface ReflectOptions {
    cognition: EvermindCognition;
    bridge: TransformerBridge;
    /** Facts recalled for the question. Default 5. */
    topK?: number;
}

export interface Reflection {
    answer: string;
    /** The facts the answer was given, sanitized. */
    facts: RecalledFact[];
}

const DEFAULT_TOP_K = 5;

const REFLECT_SYSTEM_PROMPT =
    'You answer strictly from the recalled memories provided. ' +
    'When two memories disagree, prefer the one with the higher trust and say that they disagree. ' +
    'If the memories do not contain the answer, say so plainly. ' +
    'Never rely on knowledge that is not in the memories.';

/** Recalls facts for `query` and has the model answer from them. With no facts it makes no model call. */
export async function reflect(query: string, opts: ReflectOptions): Promise<Reflection> {
    const facts = await opts.cognition.recallDetailed(query, opts.topK ?? DEFAULT_TOP_K);
    if (facts.length === 0) return { answer: NO_EVIDENCE_ANSWER, facts };
    const answer = await opts.bridge.generate(`${buildRecallContext(facts)}\n\nQuestion: ${query}`, {
        systemPrompt: REFLECT_SYSTEM_PROMPT,
        temperature: 0,
    });
    return { answer, facts };
}
