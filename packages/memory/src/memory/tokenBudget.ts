/** memory/tokenBudget.ts – Recall by token budget instead of by count. */

import { estimateTokens } from '../tokens/index.js';
import type { ScoredMemory } from './types.js';

/**
 * The hits that fit in `maxTokens`, in rank order. A hit that does not fit is
 * skipped and smaller ones after it may still be taken. The top hit is always
 * returned, so a small budget never hides the best answer.
 */
export function packToTokenBudget(hits: readonly ScoredMemory[], maxTokens: number): ScoredMemory[] {
    let used = 0;
    return hits.filter(({ entry }, rank) => {
        const cost = estimateTokens(entry.content);
        if (rank > 0 && used + cost > maxTokens) return false;
        used += cost;
        return true;
    });
}
