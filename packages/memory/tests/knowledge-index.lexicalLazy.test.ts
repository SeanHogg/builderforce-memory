/**
 * tests/knowledge-index.lexicalLazy.test.ts — the tokenizer rewrite is output-identical to the old one, and the
 * lexical tier tokenizes on first query, not on load.
 */

import { codeTokenize, createKnowledgeIndex, loadKnowledgeIndex } from '../src/retrieval/knowledge-index/index.js';
import { LexicalIndex } from '../src/retrieval/knowledge-index/lexical.js';
import { deserializeState } from '../src/retrieval/knowledge-index/serialize.js';

it('bounded lexical results equal the full ranking sliced through ties', () => {
    const index = new LexicalIndex();
    for (let i = 100; i >= 0; i--) index.set(String(i), 'term '.repeat(1 + i % 5) + 'other');
    const full = index.search('term');
    for (const n of [0, 1, 3, 10, 50, 100, 101, 200]) {
        expect(index.search('term', n)).toEqual(full.slice(0, n));
    }
});

/** The pre-optimisation implementation, inlined as the oracle. */
function oldSplitCamel(word: string): string[] {
    return word
        .replace(/([\p{Ll}\p{N}])(\p{Lu})/gu, '$1 $2')
        .replace(/(\p{Lu}+)(\p{Lu}\p{Ll})/gu, '$1 $2')
        .split(' ');
}
function oldCodeTokenize(text: string): string[] {
    const out: string[] = [];
    for (const word of text.split(/[^\p{L}\p{N}_]+/u)) {
        if (!word) continue;
        const parts = word.split('_').flatMap(oldSplitCamel).filter(Boolean).map((p) => p.toLowerCase());
        if (parts.length === 0) continue;
        out.push(...parts);
        if (parts.length > 1) out.push(word.toLowerCase());
    }
    return out;
}

const FIXTURES = [
    'resolveMembership',
    'parseHTTPResponse_v2',
    'PlanLimits enforced?',
    'snake_case_name __private _x_',
    'abc123Def456 v2Beta HTTP2Server',
    'src/billing/invoice.ts',
    'ÉcoleNormale straße ΑλφάΒήτα привет_Мир 日本語テキスト',
    'ALLCAPS lower MiXeD aB',
    '',
    '   ',
    '_',
    'a',
    'A',
    'getURLFor9Things',
];

describe('codeTokenize: matches the previous implementation', () => {
    it('camel, acronym, snake, digits and non-Latin letters', () => {
        expect(codeTokenize('parseHTTPResponse')).toEqual(['parse', 'http', 'response', 'parsehttpresponse']);
        expect(codeTokenize('snake_case')).toEqual(['snake', 'case', 'snake_case']);
        expect(codeTokenize('abc123Def')).toEqual(['abc123', 'def', 'abc123def']);
        expect(codeTokenize('привет')).toEqual(['привет']);
    });

    it.each(FIXTURES)('equals the old output for %j', (text) => {
        expect(codeTokenize(text)).toEqual(oldCodeTokenize(text));
    });
});

describe('regression: the lexical tier is built lazily', () => {
    const docs = [
        { id: 'a', text: 'resolveMembership checks plan limits' },
        { id: 'b', text: 'stripe_webhook handler for invoices' },
        { id: 'c', text: 'parseHTTPResponse reads the body' },
    ];

    it('regression: loading a persisted index does not tokenize until the first lexical search', async () => {
        const built = createKnowledgeIndex();
        await built.upsert(docs);
        const bytes = built.serialize();

        const calls: string[] = [];
        const counting = (text: string): string[] => { calls.push(text); return codeTokenize(text); };
        // The loaded index's own LexicalIndex uses the default tokenizer; assert on a LexicalIndex fed the same way.
        const lazy = new LexicalIndex({ tokenize: counting });
        for (const d of docs) lazy.set(d.id, d.text);
        expect(calls).toHaveLength(0);
        expect(lazy.size).toBe(3);
        lazy.search('membership');
        expect(calls.length).toBe(docs.length + 1);
        lazy.search('webhook');
        expect(calls.length).toBe(docs.length + 2); // only the query, no re-tokenizing of docs

        // The deserialize path itself: tokenizing is the only thing that fills the built docs, so an
        // empty built set with every card pending proves load tokenized nothing.
        const state = deserializeState(bytes);
        const internals = state.lexical as unknown as { _docs: Map<string, unknown>; _pending: Map<string, string> };
        expect(internals._docs.size).toBe(0);
        expect(internals._pending.size).toBe(3);
        expect(state.lexical.size).toBe(3);
        state.lexical.search('membership');
        expect(internals._pending.size).toBe(0);
        expect(internals._docs.size).toBe(3);

        const loaded = loadKnowledgeIndex(bytes);
        expect(loaded.size()).toBe(3);
        const hits = await loaded.search('membership');
        expect(hits[0]?.id).toBe('a');
    });

    it('regression: re-set of an already-flushed doc replaces its text', () => {
        const ix = new LexicalIndex();
        ix.set('a', 'oldterm');
        expect(ix.search('oldterm').map((h) => h.id)).toEqual(['a']);
        ix.set('a', 'newterm');
        expect(ix.search('oldterm')).toEqual([]);
        expect(ix.search('newterm').map((h) => h.id)).toEqual(['a']);
        expect(ix.size).toBe(1);
    });

    it('regression: size after deleting a flushed doc while others are pending', () => {
        const ix = new LexicalIndex();
        ix.set('a', 'alpha');
        ix.search('alpha'); // a is flushed
        ix.set('b', 'beta');
        ix.set('c', 'gamma'); // b, c pending
        ix.delete('a');
        expect(ix.size).toBe(2);
        expect(ix.search('alpha')).toEqual([]);
        expect(ix.search('beta').map((h) => h.id)).toEqual(['b']);
        expect(ix.size).toBe(2);
    });

    it('regression: set twice before any search keeps the latest text and size 1', () => {
        const ix = new LexicalIndex();
        ix.set('a', 'first');
        ix.set('a', 'second');
        expect(ix.size).toBe(1);
        expect(ix.search('first')).toEqual([]);
        expect(ix.search('second').map((h) => h.id)).toEqual(['a']);
    });

    it('regression: a throwing tokenizer does not drop the other pending docs', () => {
        let fail = true;
        const ix = new LexicalIndex({ tokenize: (t) => { if (fail && t === 'bad') throw new Error('boom'); return codeTokenize(t); } });
        ix.set('a', 'good');
        ix.set('b', 'bad');
        ix.set('c', 'fine');
        expect(() => ix.search('good')).toThrow('boom');
        expect(ix.size).toBe(3); // a indexed; b and c still pending, none dropped
        fail = false;
        expect(ix.search('fine').map((h) => h.id)).toEqual(['c']);
        expect(ix.size).toBe(3);
    });

    it('regression: lazy-built search results equal an eager build, across set/delete/re-set', () => {
        const eager = new LexicalIndex();
        const lazy = new LexicalIndex();
        const run = (ix: LexicalIndex): void => {
            ix.set('a', 'alpha beta');
            ix.set('b', 'beta gamma gammaDelta');
            ix.search('beta'); // forces a build mid-stream on one side
            ix.set('c', 'delta beta beta');
            ix.delete('a');
            ix.set('b', 'beta only');
        };
        run(eager);
        // Same operations, but the second index never searches mid-stream.
        lazy.set('a', 'alpha beta');
        lazy.set('b', 'beta gamma gammaDelta');
        lazy.set('c', 'delta beta beta');
        lazy.delete('a');
        lazy.set('b', 'beta only');
        for (const q of ['beta', 'delta', 'gamma', 'alpha']) {
            expect(lazy.search(q)).toEqual(eager.search(q));
        }
        expect(lazy.size).toBe(eager.size);
    });

    it('regression: deleting a pending doc keeps it out of results', () => {
        const ix = new LexicalIndex();
        ix.set('a', 'needle');
        ix.delete('a');
        expect(ix.size).toBe(0);
        expect(ix.search('needle')).toEqual([]);
    });
});
