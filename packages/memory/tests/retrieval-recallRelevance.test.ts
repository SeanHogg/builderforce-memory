/**
 * tests/retrieval-recallRelevance.test.ts — the shared recall relevance floor (MEM-G001, for MEM-G125).
 * The cases mirror the Builderforce API's `recallRelevance.test.ts`, whose decision logic this module now owns.
 */

import {
    RECALL_MAX_QUERY_TERMS,
    RECALL_RELEVANCE_FLOORS,
    clearsRelevanceFloor,
    filterRelevant,
    isListingQuery,
    recallQueryTerms,
    relevancePredicate,
    requiredTermMatches,
    termMatches,
} from '../src/retrieval/recallRelevance.js';
import * as retrieval from '../src/retrieval/index.js';

interface Row { id: string; text: string; score?: number }

const byText = { text: (r: Row) => r.text, vector: (r: Row) => r.score };
const ids = (rows: readonly Row[]) => rows.map((r) => r.id);

describe('RECALL_RELEVANCE_FLOORS', () => {
    test('pins the floors: vector 0.3, coverage 0.5, at most 3 terms; at most 12 query terms', () => {
        expect(RECALL_RELEVANCE_FLOORS).toEqual({ vector: 0.3, coverage: 0.5, maxRequiredTerms: 3 });
        expect(RECALL_MAX_QUERY_TERMS).toBe(12);
    });
});

describe('recallQueryTerms', () => {
    test('is the distinct content terms, in order', () => {
        expect(recallQueryTerms('deploy deploys the deploy window')).toEqual(['deploy', 'window']);
    });

    test('is capped at RECALL_MAX_QUERY_TERMS', () => {
        const words = 'alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar'.split(' ');
        expect(recallQueryTerms(words.join(' '))).toEqual(words.slice(0, 12));
    });

    test('is empty for an empty, blank or stopword-only query', () => {
        expect(recallQueryTerms('')).toEqual([]);
        expect(recallQueryTerms('   ')).toEqual([]);
        expect(recallQueryTerms('what is the')).toEqual([]);
        expect(recallQueryTerms('¿cuándo y dónde está?')).toEqual([]);
    });
});

describe('termMatches', () => {
    test('counts the distinct query content terms the text mentions', () => {
        expect(termMatches('deploy window friday', 'Deploys are allowed Monday to Thursday; no Friday window.')).toEqual({ matched: 3, total: 3 });
        expect(termMatches('deploy window kubernetes autoscaling', 'deploy window')).toEqual({ matched: 2, total: 4 });
    });

    test('matches a term of three or more characters as a substring, the way an ILIKE arm does', () => {
        expect(termMatches('deploy', 'Production deploys')).toEqual({ matched: 1, total: 1 });
    });

    test('matches a term shorter than three characters only as a whole word', () => {
        expect(termMatches('id', 'idempotent orders')).toEqual({ matched: 0, total: 1 });
        expect(termMatches('id', 'the order id is unique')).toEqual({ matched: 1, total: 1 });
        expect(termMatches('python 3', 'python 3.12 only')).toEqual({ matched: 2, total: 2 });
        expect(termMatches('python 3', 'python 2023')).toEqual({ matched: 1, total: 2 });
    });

    test('normalises the text (NFKC, lowercase) before matching', () => {
        expect(termMatches('café', 'CAFÉ menu'.normalize('NFD'))).toEqual({ matched: 1, total: 1 });
        expect(termMatches('invoice', 'ＩＮＶＯＩＣＥ')).toEqual({ matched: 1, total: 1 });
    });

    test('matches a CJK query bigram by bigram, as whole terms', () => {
        expect(termMatches('数据库迁移', '计费服务的数据库迁移分两次部署')).toEqual({ matched: 4, total: 4 });
        expect(termMatches('数据库迁移', '数据')).toEqual({ matched: 1, total: 4 });
    });

    test('has no terms for an empty or stopword-only query', () => {
        expect(termMatches('', 'anything')).toEqual({ matched: 0, total: 0 });
        expect(termMatches('what is the', 'what is the plan')).toEqual({ matched: 0, total: 0 });
    });

    test('counts at most RECALL_MAX_QUERY_TERMS terms', () => {
        const query = 'alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar';
        expect(termMatches(query, 'lima mike oscar').total).toBe(12);
        expect(termMatches(query, 'lima mike oscar').matched).toBe(1);
    });
});

describe('requiredTermMatches', () => {
    test('is half the terms, rounded up, capped at three', () => {
        expect([1, 2, 3, 4, 5, 6, 8, 12].map((n) => requiredTermMatches(n))).toEqual([1, 1, 2, 2, 3, 3, 3, 3]);
    });

    test('cannot be met by a query with no content terms', () => {
        expect(requiredTermMatches(0)).toBe(Number.POSITIVE_INFINITY);
    });

    test('takes explicit floors', () => {
        expect(requiredTermMatches(4, { vector: 0.3, coverage: 1, maxRequiredTerms: 10 })).toBe(4);
        expect(requiredTermMatches(8, { vector: 0.3, coverage: 1, maxRequiredTerms: 5 })).toBe(5);
    });
});

describe('clearsRelevanceFloor', () => {
    test('passes on either floor, inclusively, and fails below both', () => {
        expect(clearsRelevanceFloor({ vectorScore: 0.3, matched: 0, total: 4 })).toBe(true);
        expect(clearsRelevanceFloor({ vectorScore: 0.29, matched: 0, total: 4 })).toBe(false);
        expect(clearsRelevanceFloor({ vectorScore: 0, matched: 2, total: 4 })).toBe(true);
        expect(clearsRelevanceFloor({ vectorScore: 0.29, matched: 1, total: 4 })).toBe(false);
    });

    test('a candidate with no query terms clears only on its vector score', () => {
        expect(clearsRelevanceFloor({ vectorScore: 0, matched: 0, total: 0 })).toBe(false);
        expect(clearsRelevanceFloor({ vectorScore: 0.3, matched: 0, total: 0 })).toBe(true);
    });

    test('takes explicit floors', () => {
        expect(clearsRelevanceFloor({ vectorScore: 0.2, matched: 0, total: 1 }, { vector: 0.1, coverage: 1, maxRequiredTerms: 3 })).toBe(true);
    });
});

describe('filterRelevant', () => {
    test('drops a row that clears neither floor and keeps the given order', () => {
        const rows: Row[] = [
            { id: 'unrelated', text: 'standups are at 09:30' },
            { id: 'match', text: 'invoice pdfs are stored in r2' },
            { id: 'also', text: 'every invoice pdf lands in r2' },
        ];
        expect(ids(filterRelevant('invoice pdf storage', rows, byText))).toEqual(['match', 'also']);
    });

    test('returns the caller\'s own row objects', () => {
        const row: Row = { id: 'match', text: 'invoice pdf' };
        expect(filterRelevant('invoice', [row], byText)[0]).toBe(row);
    });

    test('keeps a row at exactly the vector floor with no term overlap, and drops one just below', () => {
        const rows: Row[] = [
            { id: 'at', text: 'charges are billed monthly', score: 0.3 },
            { id: 'below', text: 'charges are billed monthly', score: 0.29 },
        ];
        expect(ids(filterRelevant('invoice cadence', rows, byText))).toEqual(['at']);
    });

    test('a row with no vector score, or no vector accessor, is judged on its terms alone', () => {
        const rows: Row[] = [{ id: 'none', text: 'unrelated' }, { id: 'hit', text: 'invoice' }];
        expect(ids(filterRelevant('invoice', rows, byText))).toEqual(['hit']);
        expect(ids(filterRelevant('invoice', rows, { text: (r: Row) => r.text }))).toEqual(['hit']);
    });

    test('one term: one match is enough', () => {
        expect(ids(filterRelevant('invoice', [{ id: 'a', text: 'invoice' }, { id: 'b', text: 'billing' }], byText))).toEqual(['a']);
    });

    test('two terms: one match is enough', () => {
        expect(ids(filterRelevant('invoice storage', [{ id: 'a', text: 'invoice' }, { id: 'b', text: 'billing' }], byText))).toEqual(['a']);
    });

    test('five terms: three matches are needed', () => {
        const query = 'alpha bravo charlie delta echo';
        const rows: Row[] = [{ id: 'two', text: 'alpha bravo' }, { id: 'three', text: 'alpha bravo charlie' }];
        expect(ids(filterRelevant(query, rows, byText))).toEqual(['three']);
    });

    test('regression: eight terms — 3 matches are enough (the cap), 1 is not', () => {
        const query = 'invoice pdf storage bucket tenant retention region encryption';
        const rows: Row[] = [
            { id: 'answer', text: 'Invoice PDFs live in the R2 bucket.' },
            { id: 'weak', text: 'Invoice numbers are sequential.' },
        ];
        expect(ids(filterRelevant(query, rows, byText))).toEqual(['answer']);
    });

    test('a short query term matches a whole word, never a substring', () => {
        const rows: Row[] = [{ id: 'substring', text: 'idempotent dbx' }, { id: 'word', text: 'the db holds it' }];
        expect(ids(filterRelevant('db id', rows, byText))).toEqual(['word']);
    });

    test('a CJK query needs half its bigrams', () => {
        const rows: Row[] = [{ id: 'phrase', text: '计费服务的数据库迁移分两次部署' }, { id: 'one', text: '数据' }];
        expect(ids(filterRelevant('数据库迁移', rows, byText))).toEqual(['phrase']);
    });

    test('a query with no content terms keeps every row (a listing, not a question)', () => {
        const rows: Row[] = [{ id: 'a', text: 'standups are at 09:30' }, { id: 'b', text: 'invoice' }];
        expect(ids(filterRelevant('', rows, byText))).toEqual(['a', 'b']);
        expect(ids(filterRelevant('   ', rows, byText))).toEqual(['a', 'b']);
        expect(ids(filterRelevant('what is the', rows, byText))).toEqual(['a', 'b']);
        expect(ids(filterRelevant('où sont les', rows, byText))).toEqual(['a', 'b']);
        // Even rows the floor alone would drop.
        expect(rows.filter(relevancePredicate('what is the', byText))).toEqual([]);
    });

    test('regression: a no-answer question whose only overlap is stopwords keeps nothing', () => {
        const rows: Row[] = [
            { id: 'status', text: 'What the team does: post every update to the channel.' },
            { id: 'window', text: 'The deploy window is Monday to Thursday.' },
        ];
        expect(filterRelevant('what is the kubernetes cluster autoscaling limit', rows, byText)).toEqual([]);
    });

    test('takes explicit floors', () => {
        const rows: Row[] = [{ id: 'a', text: 'unrelated', score: 0.2 }];
        expect(ids(filterRelevant('invoice', rows, byText, { vector: 0.1, coverage: 0.5, maxRequiredTerms: 3 }))).toEqual(['a']);
        expect(ids(filterRelevant('invoice', rows, byText))).toEqual([]);
    });
});

describe('relevancePredicate', () => {
    test('agrees with filterRelevant', () => {
        const rows: Row[] = [{ id: 'a', text: 'invoice pdf' }, { id: 'b', text: 'standups' }, { id: 'c', text: 'x', score: 0.5 }];
        const clears = relevancePredicate('invoice pdf', byText);
        expect(rows.filter(clears)).toEqual(filterRelevant('invoice pdf', rows, byText));
        expect(ids(rows.filter(clears))).toEqual(['a', 'c']);
    });

    test('is the floor alone: for a query with no content terms only a row at the vector floor passes', () => {
        // The API's judgeRecallRelevance(...).clears behaves the same; the listing rule is the caller's (isListingQuery).
        const clears = relevancePredicate<Row>('what is the', byText);
        expect(clears({ id: 'a', text: 'what is the plan' })).toBe(false);
        expect(clears({ id: 'b', text: '', score: 0.29 })).toBe(false);
        expect(clears({ id: 'c', text: '', score: 0.3 })).toBe(true);
    });
});

describe('isListingQuery', () => {
    test('is true for a query with no content terms', () => {
        for (const q of ['', '   ', 'what is the', 'où sont les', '¿cuándo y dónde está?', 'a ?']) expect(isListingQuery(q)).toBe(true);
    });

    test('is false for a question with a content term, CJK and single digits included', () => {
        for (const q of ['invoice', 'what is the invoice', '数据库迁移', '3', 'de translations']) expect(isListingQuery(q)).toBe(false);
    });
});

describe('./retrieval entry', () => {
    test('exports the relevance floor', () => {
        expect(retrieval.RECALL_RELEVANCE_FLOORS).toBe(RECALL_RELEVANCE_FLOORS);
        expect(retrieval.RECALL_MAX_QUERY_TERMS).toBe(RECALL_MAX_QUERY_TERMS);
        expect(retrieval.recallQueryTerms).toBe(recallQueryTerms);
        expect(retrieval.termMatches).toBe(termMatches);
        expect(retrieval.requiredTermMatches).toBe(requiredTermMatches);
        expect(retrieval.clearsRelevanceFloor).toBe(clearsRelevanceFloor);
        expect(retrieval.isListingQuery).toBe(isListingQuery);
        expect(retrieval.relevancePredicate).toBe(relevancePredicate);
        expect(retrieval.filterRelevant).toBe(filterRelevant);
    });
});
