/**
 * tests/retrieval-recallTerms.test.ts — the shared recall stopword list and prose tokenizer (MEM-G001).
 */

import { RECALL_STOPWORDS, contentTokens, foldPlural } from '../src/retrieval/recallTerms.js';
import { recallTokens } from '../src/evermind/recall.js';
import * as retrieval from '../src/retrieval/index.js';

describe('contentTokens', () => {
    test('drops stopwords and one-character noise, keeps order and repeats', () => {
        expect(contentTokens('What is the deploy window per tenant? A deploy')).toEqual(['deploy', 'window', 'tenant', 'deploy']);
    });

    test('folds plurals so a plural question meets a singular fact', () => {
        expect(contentTokens('Logs and invoices')).toEqual(['log', 'invoice']);
    });

    test('is empty for an all-stopword question', () => {
        expect(contentTokens('what is the')).toEqual([]);
    });

    test('drops every word of the stopword list', () => {
        for (const word of RECALL_STOPWORDS) expect(contentTokens(word)).toEqual([]);
    });

    test('regression: a Cyrillic query keeps its content words', () => {
        expect(contentTokens('Как запускать миграции базы данных')).toEqual(['как', 'запускать', 'миграции', 'базы', 'данных']);
    });

    test('regression: a CJK query keeps its content terms, as character bigrams', () => {
        expect(contentTokens('数据库迁移')).toEqual(['数据', '据库', '库迁', '迁移']);
        // A fact containing the phrase shares every bigram with the question.
        const fact = new Set(contentTokens('计费服务的数据库迁移分两次部署'));
        for (const term of contentTokens('数据库迁移')) expect(fact.has(term)).toBe(true);
    });

    test('regression: Katakana keeps the long-vowel mark inside the run (Script_Extensions)', () => {
        expect(contentTokens('データベース')).toEqual(['デー', 'ータ', 'タベ', 'ベー', 'ース']);
    });

    test('regression: a Devanagari word with combining marks stays one token', () => {
        expect(contentTokens('नमस्ते')).toEqual(['नमस्ते']);
    });

    test('regression: NFD and NFC spellings give the same tokens', () => {
        expect(contentTokens('café'.normalize('NFD'))).toEqual(contentTokens('café'.normalize('NFC')));
    });

    test('regression: İstanbul is one token (its lowercase carries a combining dot)', () => {
        expect(contentTokens('İstanbul')).toHaveLength(1);
    });

    test('regression: a word whose folded form is a stopword is dropped', () => {
        expect(contentTokens('uses needs wants')).toEqual([]);
    });

    test('regression: a single-digit number is kept', () => {
        expect(contentTokens('python 3')).toEqual(['python', '3']);
    });

    test('keeps Hangul words whole, without bigrams (Korean is written with spaces) — deliberate', () => {
        expect(contentTokens('데이터베이스 마이그레이션')).toEqual(['데이터베이스', '마이그레이션']);
    });

    test('keeps a lone CJK character and splits mixed-script runs', () => {
        expect(contentTokens('税')).toEqual(['税']);
        expect(contentTokens('api数据')).toEqual(['api', '数据']);
    });

    test('is exported from the ./retrieval entry', () => {
        expect(retrieval.contentTokens).toBe(contentTokens);
        expect(retrieval.RECALL_STOPWORDS).toBe(RECALL_STOPWORDS);
        expect(retrieval.foldPlural).toBe(foldPlural);
    });
});

describe('foldPlural', () => {
    test('drops one trailing s from a longer word', () => {
        expect(foldPlural('logs')).toBe('log');
        expect(foldPlural('invoices')).toBe('invoice');
    });

    test('keeps short words and -ss words', () => {
        expect(foldPlural('bus')).toBe('bus');
        expect(foldPlural('access')).toBe('access');
    });

    test('regression: keeps -us and -is words, which are not plurals', () => {
        expect(foldPlural('status')).toBe('status');
        expect(foldPlural('analysis')).toBe('analysis');
        expect(foldPlural('campus')).toBe('campus');
    });

    test('folds a singular ending in s too — a known, accepted collision', () => {
        expect(foldPlural('news')).toBe('new');
    });

    test('returns a prefix of the word, so a substring match still finds both forms', () => {
        for (const w of ['logs', 'status', 'deploys']) expect(w.startsWith(foldPlural(w))).toBe(true);
    });
});

describe('recallTokens on the shared stopword list', () => {
    /** The Evermind recall stopword set as it was before it moved to retrieval/recallTerms.ts. */
    const PREVIOUS_STOPWORDS = [
        'the', 'a', 'an', 'and', 'or', 'to', 'of', 'in', 'on', 'for', 'with', 'is', 'are',
        'be', 'as', 'at', 'by', 'it', 'this', 'that', 'from', 'you', 'your', 'i', 'we',
        'they', 'he', 'she', 'can', 'will', 'how', 'do', 'does', 'what', 'why', 'when',
        'which', 'use', 'using', 'used', 'please', 'need', 'want', 'me', 'my', 'so', 'if',
    ];

    test('regression: every word that was already a recall stopword is still dropped', () => {
        for (const word of PREVIOUS_STOPWORDS) {
            expect(RECALL_STOPWORDS.has(word)).toBe(true);
            expect(recallTokens(`${word} invoice`)).toEqual(['invoice']);
        }
    });

    test('regression: recallTokens keeps its own tokenization (no plural folding, underscores kept)', () => {
        expect(recallTokens('How do I Fix the X bug in api_v2 logs?')).toEqual(['fix', 'bug', 'api_v2', 'logs']);
    });

    test('drops the added function words too', () => {
        expect(recallTokens('rate limit per tenant was raised')).toEqual(['rate', 'limit', 'tenant', 'raised']);
    });
});
