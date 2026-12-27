/**
 * rag/assembleContext.ts — turning ranked passages into a citable prompt block.
 *
 * Two pieces, both the ONE implementation:
 *   • {@link formatCitationBlock} — the numbered citation format (`[n] header\nbody`). The
 *     grounded prompt (`EnterpriseRetriever.buildGroundedPrompt`) and the budgeted context
 *     assembly below both render through it, so there is a single citation formatter.
 *   • {@link assembleContext} — dedup, whitespace compression, a hard token budget and
 *     numbered citations over any list of hits.
 *
 * Engine-free: it imports only the token heuristic.
 */

import { estimateTokens } from '../tokens/index.js';

/** One numbered, citable block: `[n] header` on the first line, `body` below it. */
export function formatCitationBlock(n: number, header: string, body: string): string {
    return `[${n}] ${header}\n${body}`;
}

export interface AssembleContextOptions<T> {
    /** Hard cap on the estimated tokens of the assembled text. */
    tokenBudget: number;
    /** The passage text of a hit. */
    textOf: (item: T) => string;
    /** The citation header of a hit (what follows its `[n]`). */
    headerOf: (item: T) => string;
    /** Token estimate. Default: the package's `estimateTokens`. */
    estimateTokens?: (text: string) => number;
}

export interface AssembledPassages<T> {
    /** The citation blocks, joined by a blank line. */
    text: string;
    /** Estimated tokens of {@link text}. */
    tokens: number;
    /** The hits that made it in, in citation order (`kept[i]` is `[i + 1]`). */
    kept: T[];
    /** Hits dropped because their (whitespace-compressed) text was already present. */
    duplicatesRemoved: number;
    /** Hits dropped because they would exceed the budget. */
    droppedForBudget: number;
}

/**
 * Walks `items` best first and keeps those that are new and fit: a hit whose compressed
 * text equals, or is contained in, one already kept is a duplicate; a hit that would push
 * the running estimate over `tokenBudget` is skipped (a later, smaller one may still fit).
 */
export function assembleContext<T>(items: readonly T[], options: AssembleContextOptions<T>): AssembledPassages<T> {
    const estimate = options.estimateTokens ?? estimateTokens;
    const kept: T[] = [];
    // Compressed input cannot contain a newline, so matches cannot span
    // the blank line separating two citations.
    let text = '';
    let tokens = 0;
    let duplicatesRemoved = 0;
    let droppedForBudget = 0;
    for (const item of items) {
        const compressed = options.textOf(item).replace(/\s+/g, ' ').trim();
        if (kept.length && text.includes(compressed)) {
            duplicatesRemoved++;
            continue;
        }
        const block = formatCitationBlock(kept.length + 1, options.headerOf(item), compressed);
        const t = estimate(block) + (kept.length > 0 ? 1 : 0);
        if (tokens + t > options.tokenBudget) {
            droppedForBudget++;
            continue;
        }
        text += kept.length ? '\n\n' + block : block;
        kept.push(item);
        tokens += t;
    }
    return { text, tokens, kept, duplicatesRemoved, droppedForBudget };
}
