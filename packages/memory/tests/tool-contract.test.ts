/**
 * tests/tool-contract.test.ts — MEM-G117: the one memory tool contract (v2).
 * Every memory implementation builds its schema and its rejections from this module.
 */

import {
    MEMORY_TOOL_NAMES,
    MEMORY_TOOL_PARAMS,
    MEMORY_TTL_MAX_DAYS,
    MEMORY_TTL_MS_PER_DAY,
    formatMemoryHit,
    memoryArgsError,
    memoryFailureText,
    memoryJsonSchema,
    renamedMemoryParamError,
    unsupportedMemoryParamError,
} from '../src/tool-contract/index.js';

test('regression: topK and k are rejected on memory_recall, naming limit', () => {
    expect(renamedMemoryParamError('memory_recall', { query: 'q', topK: 3 })).toBe('topK was renamed to limit in memory tool contract v2.');
    expect(renamedMemoryParamError('memory_recall', { query: 'q', k: 3 })).toMatch(/^k was renamed to limit/);
});

test('regression: ttl_days is rejected on memory_remember, naming ttlMs and the conversion', () => {
    const error = renamedMemoryParamError('memory_remember', { key: 'a', content: 'b', ttl_days: 2 });
    expect(error).toMatch(/^ttl_days was renamed to ttlMs/);
    expect(error).toMatch(/multiply days by 86400000/);
    expect(MEMORY_TTL_MS_PER_DAY).toBe(86_400_000);
});

test('a renamed name is only rejected on the tool it belonged to, and undefined counts as absent', () => {
    expect(renamedMemoryParamError('memory_forget', { key: 'a', topK: 1 })).toBeNull();
    expect(renamedMemoryParamError('memory_recall', { query: 'q', topK: undefined })).toBeNull();
    expect(renamedMemoryParamError('memory_recall', { query: 'q', limit: 2 })).toBeNull();
});

test('an unsupported parameter is rejected with the reason, not dropped', () => {
    expect(unsupportedMemoryParamError({ scope: 'tenant' }, { scope: 'one flat store' })).toBe('scope is not supported here: one flat store');
    expect(unsupportedMemoryParamError({ key: 'a' }, { scope: 'one flat store' })).toBeNull();
    expect(memoryArgsError('memory_recall', { topK: 1 }, { scope: 'x' })).toMatch(/^topK was renamed/);
});

test('every failure reads `<tool> failed: <message>`', () => {
    expect(memoryFailureText('memory_forget', 'key is required')).toBe('memory_forget failed: key is required');
});

test('regression: an Error contributes its message only, never `Error: …`', () => {
    expect(memoryFailureText('memory_recall', new Error('down'))).toBe('memory_recall failed: down');
    expect(memoryFailureText('memory_recall', new TypeError('bad'))).toBe('memory_recall failed: bad');
});

test("regression: memory-lancedb's text and memoryId are rejected on their own tool only, naming content and key", () => {
    expect(renamedMemoryParamError('memory_remember', { text: 'x' })).toBe('text was renamed to content in memory tool contract v2.');
    expect(renamedMemoryParamError('memory_forget', { memoryId: 'x' })).toBe('memoryId was renamed to key in memory tool contract v2.');
    expect(renamedMemoryParamError('memory_recall', { query: 'q', text: 'x' })).toBeNull();
    expect(renamedMemoryParamError('memory_remember', { key: 'a', content: 'b', memoryId: 'x' })).toBeNull();
});

test('regression: ttlMs is capped at 365 days in every schema built from the table', () => {
    expect(MEMORY_TTL_MAX_DAYS).toBe(365);
    expect(memoryJsonSchema('memory_remember').properties.ttlMs).toMatchObject({ maximum: 365 * MEMORY_TTL_MS_PER_DAY });
});

test('the JSON schema is built from the canonical table, camelCase, with omissions and notes', () => {
    expect(MEMORY_TOOL_NAMES).toEqual(['memory_recall', 'memory_remember', 'memory_forget']);
    const remember = memoryJsonSchema('memory_remember');
    expect(Object.keys(remember.properties)).toEqual(['key', 'content', 'tags', 'importance', 'ttlMs', 'scope']);
    expect(remember.required).toEqual(['key', 'content']);
    expect(remember.properties.ttlMs).toMatchObject({ type: 'integer', minimum: 1 });
    expect(remember.properties.scope.enum).toEqual(['tenant', 'project', 'ticket', 'agent']);

    const recall = memoryJsonSchema('memory_recall', { notes: { limit: '(max 5)' }, max: { limit: 5 } });
    expect(recall.properties.limit).toMatchObject({ type: 'integer', minimum: 1, maximum: 5 });
    expect(recall.properties.limit.description).toMatch(/\(max 5\)$/);

    const noScope = memoryJsonSchema('memory_remember', { omit: ['scope', 'key'] });
    expect(Object.keys(noScope.properties)).not.toContain('scope');
    expect(noScope.required).toEqual(['content']);
    expect(Object.keys(MEMORY_TOOL_PARAMS)).toEqual([...MEMORY_TOOL_NAMES]);
});

test('a recalled memory renders as a bullet with score, tags and clipped content', () => {
    expect(formatMemoryHit({ key: 'k', content: 'abcdef', score: 0.5, tags: ['t'], label: '(lost)' }, 3)).toBe('• k score=0.500 tags=[t] (lost)\n  abc…');
    expect(formatMemoryHit({ key: 'k', content: 'abc' }, 10)).toBe('• k\n  abc');
});
