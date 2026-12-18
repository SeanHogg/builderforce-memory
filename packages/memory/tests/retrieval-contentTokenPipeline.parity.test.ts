/**
 * tests/retrieval-contentTokenPipeline.parity.test.ts — MEM-G121.
 *
 * `contentTokens` (recall) and `webIndexTokens` (the persisted web-search index) now run on ONE
 * pipeline (`src/retrieval/contentTokenPipeline.ts`). This proves the move changed no term in
 * either profile: each is compared with a FROZEN copy of its pre-change implementation (recall:
 * memory 2026.10.111 `recallTerms.ts`; web: Builderforce API `domain/webSearch/textIndex.ts`
 * `tokenize`, analyzer version 2) over a fixed corpus plus a seeded random corpus of mixed
 * scripts, and a few outputs are pinned literally so the oracles themselves cannot drift.
 *
 * The oracles are test fixtures, not code: never import them from src.
 */

import { RECALL_STOPWORDS, contentTokens } from '../src/retrieval/recallTerms.js';
import { WEB_INDEX_MAX_TERM_LENGTH, WEB_INDEX_TOKENIZER_VERSION, webIndexTokens } from '../src/retrieval/webIndexTerms.js';
import * as retrieval from '../src/retrieval/index.js';

// ── Frozen oracle: recall contentTokens @ 2026.10.111 ────────────────────────────────────────
const recallOracle = (() => {
    const WORD_RUN = /[\p{L}\p{M}\p{N}]+/gu;
    const NUMBER = /^\p{N}+$/u;
    const UNSPACED = /[\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]+/u;
    const SEGMENT = /[\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]+|[^\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]+/gu;
    const foldPlural = (word: string): string =>
        (word.length > 3 && word.endsWith('s') && !/(?:ss|us|is)$/.test(word) ? word.slice(0, -1) : word);
    const bigrams = (segment: string): string[] => {
        const chars = [...segment];
        if (chars.length === 1) return chars;
        const out: string[] = [];
        for (let i = 0; i + 1 < chars.length; i++) out.push(chars[i]! + chars[i + 1]!);
        return out;
    };
    const wordTerm = (word: string): string | null => {
        if ([...word].length < 2 && !NUMBER.test(word)) return null;
        const folded = foldPlural(word);
        return RECALL_STOPWORDS.has(word) || RECALL_STOPWORDS.has(folded) ? null : folded;
    };
    return (text: string): string[] => {
        const out: string[] = [];
        for (const run of text.normalize('NFKC').toLowerCase().match(WORD_RUN) ?? []) {
            for (const segment of run.match(SEGMENT) ?? []) {
                if (UNSPACED.test(segment)) out.push(...bigrams(segment));
                else {
                    const term = wordTerm(segment);
                    if (term !== null) out.push(term);
                }
            }
        }
        return out;
    };
})();

// ── Frozen oracle: Builderforce API web tokenize, WEB_SEARCH_ANALYZER_VERSION 2 ──────────────
const webOracle = (() => {
    const MAX_INDEXED_TERM_LENGTH = 128;
    const stem = (term: string): string => {
        if (term.length > 5 && term.endsWith('ing')) return term.slice(0, -3);
        if (term.length > 4 && (term.endsWith('ied') || term.endsWith('ies'))) return `${term.slice(0, -3)}y`;
        if (term.length > 4 && term.endsWith('ed')) return term.slice(0, -2);
        if (term.length > 4 && term.endsWith('es')) return term.slice(0, -2);
        if (term.length > 3 && term.endsWith('s') && !term.endsWith('ss')) return term.slice(0, -1);
        return term;
    };
    return (text: string): string[] =>
        (text.toLowerCase().normalize('NFKC').match(/[\p{L}\p{N}]{2,}/gu) ?? [])
            .filter((term) => !RECALL_STOPWORDS.has(term))
            .map(stem)
            .filter((term) => term.length <= MAX_INDEXED_TERM_LENGTH);
})();

// ── Corpus ───────────────────────────────────────────────────────────────────────────────────
const FIXED_CORPUS: readonly string[] = [
    '',
    '   ',
    'What is the deploy window per tenant? A deploy',
    'Logs and invoices', 'uses needs wants', 'status analysis campus access bus news',
    'Testing the batteries, tested quickly; studies applied boxes classes',
    'python 3 and node 20 on 4 cores, v2 api_v2 x86-64 1.5GB',
    'café', 'café'.normalize('NFD'), 'naïve résumé Ångström façade', 'İstanbul ǅemal',
    'ℌello ℭharlie Ⅻ ﬁnance Ａｐｉ ①②', 'ß Straße STRASSE ẞ',
    'Как запускать миграции базы данных', 'Ελληνικά δεδομένα', 'نص عربي مع أرقام ١٢٣',
    'नमस्ते दुनिया', 'สวัสดีครับ',
    '数据库迁移', '计费服务的数据库迁移分两次部署', 'データベース', '税', 'api数据 v2データ', '東京タワーへ行く',
    '데이터베이스 마이그레이션',
    '𠀀𠀁𠀂 𝐀𝐁𝐂 😀emoji',
    'Where are the los datos über die Datenbank für la base de données?',
    'más tambien après être daß können',
    'x'.repeat(128), 'x'.repeat(129), `${'x'.repeat(128)}ing`, `${'x'.repeat(127)}s`, `${'y'.repeat(130)}s`,
    '𠀀'.repeat(64), '𠀀'.repeat(65), `${'é'.repeat(64)}`, `${'é'.repeat(70)}`,
    [...RECALL_STOPWORDS].join(' '),
    [...RECALL_STOPWORDS].map((w) => `${w}s`).join(' '),
    [...RECALL_STOPWORDS].map((w) => w.toUpperCase()).join(', '),
];

/** Pieces chosen to hit every policy difference: marks, NFKC/case order, CJK, digits, suffixes, stopwords. */
const PIECES: readonly string[] = [
    'a', 'b', 'e', 's', 'i', 'n', 'g', 'd', 't', 'y', 'x', 'u', 'k', '3', '7', '42', '٣',
    ' ', ' ', ' ', '-', '_', '.', "'", '\n',
    'é', 'é', 'İ', 'ß', 'ẞ', 'ℌ', 'Ⅻ', 'ﬁ', 'Ａ', '①', 'Ǆ',
    '数', '据', '库', 'デ', 'ー', 'タ', 'ひ', '々', '데', '이', 'к', 'Д', 'λ', 'न', '्', 'े', 'ั', '𠀀', '😀',
    'the', 'uses', 'los', 'über', 'ing', 'ies', 'ied', 'ed', 'es', 'ss', 'us', 'is', 'test', 'battery', 'run',
];

function seededCorpus(count: number, seed: number): string[] {
    let state = seed >>> 0;
    const next = (): number => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state; };
    const out: string[] = [];
    for (let i = 0; i < count; i++) {
        const length = 1 + (next() % 24);
        let text = '';
        for (let j = 0; j < length; j++) text += PIECES[next() % PIECES.length];
        out.push(text);
    }
    return out;
}

const CORPUS: readonly string[] = [...FIXED_CORPUS, ...seededCorpus(5000, 0x6d656d21)];

// ── Parity ───────────────────────────────────────────────────────────────────────────────────
describe('MEM-G121: one content-token pipeline, both profiles byte-identical to before', () => {
    test('regression: recall profile: contentTokens equals the pre-change implementation on every corpus text', () => {
        for (const text of CORPUS) expect({ text, terms: contentTokens(text) }).toEqual({ text, terms: recallOracle(text) });
    });

    test('regression: web profile: webIndexTokens equals the API analyzer v2 on every corpus text', () => {
        for (const text of CORPUS) expect({ text, terms: webIndexTokens(text) }).toEqual({ text, terms: webOracle(text) });
    });

    test('the profiles really differ (so parity is not vacuous)', () => {
        const differing = CORPUS.filter((t) => JSON.stringify(contentTokens(t)) !== JSON.stringify(webIndexTokens(t)));
        expect(differing.length).toBeGreaterThan(CORPUS.length / 4);
    });
});

describe('pinned outputs (guard the oracles too)', () => {
    test('stemming: web stems -ing/-ed/-ies/-es, recall only folds one -s', () => {
        const text = 'Testing the batteries, tested quickly';
        expect(webIndexTokens(text)).toEqual(['test', 'battery', 'test', 'quickly']);
        expect(contentTokens(text)).toEqual(['testing', 'batterie', 'tested', 'quickly']);
    });

    test('stopwords: web tests the raw word only, recall the folded form too', () => {
        expect(webIndexTokens('uses needs wants')).toEqual(['use', 'need', 'want']);
        expect(contentTokens('uses needs wants')).toEqual([]);
        for (const word of RECALL_STOPWORDS) expect(webIndexTokens(word)).toEqual([]);
    });

    test('digits: web drops a lone digit, recall keeps it', () => {
        expect(webIndexTokens('python 3 v2')).toEqual(['python', 'v2']);
        expect(contentTokens('python 3 v2')).toEqual(['python', '3', 'v2']);
    });

    test('CJK: web keeps one run (mixed-script runs whole), recall emits bigrams', () => {
        expect(webIndexTokens('api数据 数据库迁移')).toEqual(['api数据', '数据库迁移']);
        expect(contentTokens('api数据 数据库迁移')).toEqual(['api', '数据', '数据', '据库', '库迁', '迁移']);
    });

    test('combining marks: a mark splits a web run, recall keeps the word whole', () => {
        // न म स ् त े: the virama (्) and vowel sign (े) end runs; "त" alone is too short.
        expect(webIndexTokens('नमस्ते')).toEqual(['नमस']);
        expect(contentTokens('नमस्ते')).toEqual(['नमस्ते']);
        expect(webIndexTokens('café'.normalize('NFD'))).toEqual(['café'.normalize('NFC')]);
    });

    test('normalisation order: web lowercases before NFKC, so a compatibility capital survives', () => {
        expect(webIndexTokens('ℌello')).toEqual(['Hello']);
        expect(contentTokens('ℌello')).toEqual(['hello']);
    });

    test('oversized terms: the web cap is in UTF-16 code units after stemming; recall has none', () => {
        expect(WEB_INDEX_MAX_TERM_LENGTH).toBe(128);
        expect(webIndexTokens('x'.repeat(128))).toEqual(['x'.repeat(128)]);
        expect(webIndexTokens('x'.repeat(129))).toEqual([]);
        expect(webIndexTokens(`${'x'.repeat(128)}ing`)).toEqual(['x'.repeat(128)]);
        expect(webIndexTokens('𠀀'.repeat(64))).toEqual(['𠀀'.repeat(64)]);
        expect(webIndexTokens('𠀀'.repeat(65))).toEqual([]);
        expect(contentTokens('x'.repeat(500))).toEqual(['x'.repeat(500)]);
    });
});

describe('the ./retrieval surface', () => {
    test('exports the web analyzer and its identity constants', () => {
        expect(retrieval.webIndexTokens).toBe(webIndexTokens);
        expect(retrieval.WEB_INDEX_TOKENIZER_VERSION).toBe(2);
        expect(retrieval.WEB_INDEX_MAX_TERM_LENGTH).toBe(128);
        expect(WEB_INDEX_TOKENIZER_VERSION).toBe(2);
    });

    test('does not export the pipeline internals (a caller picks a named analyzer)', () => {
        const names = Object.keys(retrieval);
        expect(names).not.toContain('analyzeContent');
        expect(names).not.toContain('webIndexStem');
    });
});
