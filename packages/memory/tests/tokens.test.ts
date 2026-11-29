import { CHARS_PER_TOKEN, estimateTokens } from '../src/tokens/index.js';

describe('tokens', () => {
    it('regression: estimateTokens is derived from the named CHARS_PER_TOKEN constant', () => {
        expect(CHARS_PER_TOKEN).toBe(4);
        expect(estimateTokens('')).toBe(0);
        expect(estimateTokens('x'.repeat(CHARS_PER_TOKEN))).toBe(1);
        expect(estimateTokens('x'.repeat(CHARS_PER_TOKEN + 1))).toBe(2);
    });
});
