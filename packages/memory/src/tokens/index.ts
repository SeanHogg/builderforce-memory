/**
 * tokens — the ONE token-count heuristic, for every place that has no tokenizer: telemetry
 * cost fallbacks, hand-off budgets, context assembly and chunk budgeting. Engine-free
 * (`@seanhogg/builderforce-memory/tokens`).
 */

/** ~4 characters per token, the usual English/code budgeting average. */
export const CHARS_PER_TOKEN = 4;

/**
 * An empty string is 0 tokens; any non-empty string is at least 1 (the ceiling), so no
 * separate floor is needed.
 */
export function estimateTokens(text: string): number {
    return Math.ceil(text.length / CHARS_PER_TOKEN);
}
