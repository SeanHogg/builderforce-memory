/** tests/token-budget.test.ts — recall by token budget (4 characters count as one token). */

import 'fake-indexeddb/auto';
import { MemoryStore } from '../src/memory/MemoryStore.js';
import { packToTokenBudget } from '../src/memory/tokenBudget.js';
import type { ScoredMemory } from '../src/memory/types.js';

const hit = (key: string, tokens: number): ScoredMemory => ({ entry: { key, content: 'x'.repeat(tokens * 4), timestamp: 0 }, score: 1 });
const keys = (hits: ScoredMemory[]) => hits.map((h) => h.entry.key);

it('skips what does not fit and goes on; the exact budget fits', () => {
    expect(keys(packToTokenBudget([hit('a', 4), hit('big', 10), hit('b', 6), hit('c', 1)], 10))).toEqual(['a', 'b']);
});

it('always returns the top hit, and counts it', () => {
    expect(keys(packToTokenBudget([hit('big', 50), hit('small', 1)], 10))).toEqual(['big']);
    expect(packToTokenBudget([], 10)).toEqual([]);
});

it('recallRanked applies maxTokens', async () => {
    const store = new MemoryStore({ dbName: 'token-budget' });
    await store.remember('a', 'alpha beta gamma');
    await store.remember('b', 'alpha and a much longer sentence that costs more');
    expect((await store.recallRanked('alpha', 5)).hits).toHaveLength(2);
    expect(keys((await store.recallRanked('alpha', 5, undefined, { maxTokens: 5 })).hits)).toEqual(['a']);
});
