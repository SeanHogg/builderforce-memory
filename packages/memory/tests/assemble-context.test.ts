/**
 * tests/assemble-context.test.ts — the ONE citation formatter and the budgeted context assembly,
 * the shared tokens heuristic, and the exported LexicalIndex with its injectable tokenizer.
 */

import { assembleContext, formatCitationBlock } from '../src/rag/assembleContext.js';
import { buildGroundedPrompt, type RetrievedPassage } from '../src/rag/EnterpriseRetriever.js';
import { estimateTokens } from '../src/tokens/index.js';
import { estimateTokens as pricingEstimateTokens } from '../src/telemetry/pricing.js';
import { defaultEstimateTokens } from '../src/handoff/budget.js';
import { LexicalIndex } from '../src/retrieval/knowledge-index/lexical.js';
import { tokenize } from '../src/similarity/index.js';

const passage = (id: string, text: string, extra: Partial<RetrievedPassage> = {}): RetrievedPassage =>
    ({ id, text, score: 1, sourceId: `src-${id}`, metadata: {}, ...extra });

describe('formatCitationBlock', () => {
    it('numbers a block: [n] header, then the body on the next line', () => {
        expect(formatCitationBlock(3, 'Doc (u)', 'body text')).toBe('[3] Doc (u)\nbody text');
    });

    it('regression: buildGroundedPrompt renders through it and keeps its exact format', () => {
        const prompt = buildGroundedPrompt('why?', [
            passage('1', 'first body', { title: 'Title', uri: 'https://x' }),
            passage('2', 'second body'),
        ]);
        expect(prompt).toBe(
            'Passages:\n\n[1] Title (https://x)\nfirst body\n\n[2] src-2\nsecond body\n\nQuestion: why?\n\nAnswer, citing passages by number:',
        );
    });
});

describe('assembleContext', () => {
    const opts = (tokenBudget: number) => ({ tokenBudget, textOf: (p: { text: string }) => p.text, headerOf: (p: { id: string }) => p.id });

    it('numbers kept hits in order and compresses whitespace', () => {
        const out = assembleContext([{ id: 'a', text: 'one   two\n three' }, { id: 'b', text: 'four' }], opts(1000));
        expect(out.text).toBe('[1] a\none two three\n\n[2] b\nfour');
        expect(out.kept.map((k) => k.id)).toEqual(['a', 'b']);
        expect(out.duplicatesRemoved).toBe(0);
        expect(out.droppedForBudget).toBe(0);
    });

    it('drops a hit already present in a kept block (equal or contained text)', () => {
        const out = assembleContext(
            [{ id: 'a', text: 'alpha beta gamma' }, { id: 'b', text: 'alpha  beta gamma' }, { id: 'c', text: 'beta gamma' }],
            opts(1000),
        );
        expect(out.kept.map((k) => k.id)).toEqual(['a']);
        expect(out.duplicatesRemoved).toBe(2);
    });

    it('stops at the token budget but lets a later smaller hit still fit', () => {
        const big = { id: 'big', text: 'x'.repeat(400) };
        const small = { id: 'small', text: 'tiny' };
        const first = assembleContext([small, big, { id: 'small2', text: 'wee' }], opts(20));
        expect(first.kept.map((k) => k.id)).toEqual(['small', 'small2']);
        expect(first.droppedForBudget).toBe(1);
        expect(first.tokens).toBeLessThanOrEqual(20);
    });

    it('honours a custom token estimate', () => {
        const out = assembleContext([{ id: 'a', text: 'abc' }, { id: 'b', text: 'def' }], { ...opts(10), estimateTokens: () => 6 });
        expect(out.kept).toHaveLength(1);
        expect(out.droppedForBudget).toBe(1);
    });
});

describe('estimateTokens', () => {
    it('regression: the telemetry and hand-off estimators are the one canonical function', () => {
        expect(pricingEstimateTokens).toBe(estimateTokens);
        expect(defaultEstimateTokens).toBe(estimateTokens);
        expect(estimateTokens('')).toBe(0);
        expect(estimateTokens('a')).toBe(1);
        expect(estimateTokens('x'.repeat(401))).toBe(101);
    });
});

describe('LexicalIndex', () => {
    it('regression: defaults to the code-aware tokenizer, and the limit is optional', () => {
        const index = new LexicalIndex();
        index.set('a', 'retryPolicy handler');
        index.set('b', 'unrelated words');
        expect(index.search('retry policy', 5).map((h) => h.id)).toEqual(['a']);
        expect(index.search('retry policy').map((h) => h.id)).toEqual(['a']);
    });

    it('takes an injected tokenizer, and returns every positive hit without a limit', () => {
        const index = new LexicalIndex({ tokenize });
        index.set('a', 'retryPolicy');
        index.set('b', 'retry again retry');
        index.set('c', 'retry');
        // The plain tokenizer keeps `retryPolicy` whole, so 'a' does not match.
        expect(index.search('retry policy').map((h) => h.id).sort()).toEqual(['b', 'c']);
        expect(index.search('retry', 1)).toHaveLength(1);
        expect(index.search('retry', 0)).toEqual([]);
        expect(index.size).toBe(3);
    });
});
