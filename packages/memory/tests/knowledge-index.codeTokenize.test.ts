/**
 * tests/knowledge-index.codeTokenize.test.ts — `codeTokenize` is the ONE code-aware tokenizer: the cases the
 * native `bf-index` `terms.rs` and the repo map's term mirror pinned (both retired in its favour) hold here.
 */

import { codeTokenize } from '../src/retrieval/knowledge-index/index.js';
import { LexicalIndex } from '../src/retrieval/knowledge-index/lexical.js';

/** The identifier's parts without the whole compound (`codeTokenize` appends the compound after its parts). */
const parts = (word: string): string[] => {
    const tokens = codeTokenize(word);
    return tokens.length > 1 ? tokens.slice(0, -1) : tokens;
};

describe('codeTokenize: the cases terms.rs pinned', () => {
    it('splits camel, snake and acronyms', () => {
        expect(parts('resolveMembership')).toEqual(['resolve', 'membership']);
        expect(parts('resolve_membership')).toEqual(['resolve', 'membership']);
        expect(parts('parseHTTPResponse')).toEqual(['parse', 'http', 'response']);
        expect(parts('PlanLimits')).toEqual(['plan', 'limits']);
    });

    it('splits the doc example parseHTTPResponse_v2 into parse, http, response, v2 and keeps the compound', () => {
        expect(codeTokenize('parseHTTPResponse_v2')).toEqual(['parse', 'http', 'response', 'v2', 'parsehttpresponse_v2']);
    });

    it('a query word matches a compound name and the compound matches the words', () => {
        const q = codeTokenize('where are PlanLimits enforced?');
        for (const t of ['plan', 'limits', 'planlimits', 'enforced']) expect(q).toContain(t);
        const name = codeTokenize('PlanLimits');
        for (const t of ['plan', 'limits', 'planlimits']) expect(name).toContain(t);
    });

    it('a path yields its segments, file stem and extension', () => {
        expect(codeTokenize('src/svc/b.ts')).toEqual(['src', 'svc', 'b', 'ts']);
    });
});

describe('regression: one tokenizer for the keyword tier and the query', () => {
    it('regression: a snake_case, a camelCase and a spaced query all reach the same document', () => {
        const index = new LexicalIndex();
        index.set('a', 'resolveMembership');
        index.set('b', 'unrelated thing');
        for (const query of ['resolveMembership', 'resolve_membership', 'resolve membership']) {
            expect(index.search(query).map((h) => h.id)).toEqual(['a']);
        }
    });
});
