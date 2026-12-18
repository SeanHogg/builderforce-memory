/**
 * The persisted web-search index analyzer (MEM-G121): the terms the Builderforce API writes to
 * `web_search_terms` for a crawled page, and reads for a query.
 *
 * It is the SAME pipeline as recall's {@link contentTokens} (`contentTokenPipeline.ts`) under a
 * different policy, because stored terms must not change when recall's tokenizer does. Where the
 * two policies differ, and why each difference is kept:
 *
 *   | decision            | recall (`contentTokens`)          | web index (`webIndexTokens`)          |
 *   |---------------------|-----------------------------------|---------------------------------------|
 *   | normalisation order | NFKC, then lowercase              | lowercase, then NFKC                  |
 *   | word run            | letters, combining marks, digits  | letters and digits (a mark splits)    |
 *   | Chinese / Japanese  | character bigrams                 | the whole run is one term             |
 *   | one-character word  | dropped, unless all digits        | dropped, digits too                   |
 *   | stopword test       | the word or its folded form       | the word as written only              |
 *   | stemmer             | {@link foldPlural} (prefix-safe)  | {@link webIndexStem} (-ing/-ied/-ies/-ed/-es/-s) |
 *   | longest term        | unbounded                         | {@link WEB_INDEX_MAX_TERM_LENGTH} UTF-16 units |
 *
 * Every one of those changes stored terms, so none can be aligned without re-indexing every page.
 * The stopword SET is the one shared {@link RECALL_STOPWORDS}.
 *
 * ANALYZER IDENTITY — the inputs that determine every term this function returns:
 *   1. {@link WEB_INDEX_TOKENIZER_VERSION}: bumped on ANY change to the web policy below
 *      (normalisation order, word run, CJK handling, minimum length, stopword test, the
 *      {@link webIndexStem} rules, {@link WEB_INDEX_MAX_TERM_LENGTH}) or to the shared pipeline
 *      in a way that changes web output. Unicode data of the JS engine (NFKC tables, `\p{L}`)
 *      is an implicit input not covered by this number.
 *   2. The contents of {@link RECALL_STOPWORDS}, which a memory release can grow without
 *      bumping (1). A host fingerprints the set itself (a sorted digest), as the API does.
 * A host's analyzer fingerprint must cover both (1) and (2).
 *
 * Pure and dependency-free: safe in a Worker, in Node, and in a browser bundle.
 */

import { analyzeContent, type ContentTokenPolicy } from './contentTokenPipeline.js';
import { RECALL_STOPWORDS } from './recallTerms.js';

/**
 * The version of the web index policy (see the identity notes above). Starts at 2 on purpose:
 * it continues the Builderforce API's `WEB_SEARCH_ANALYZER_VERSION`, whose version 2 is exactly
 * this splitter + stemmer + the shared stopwords, so the API can adopt this number with no
 * change to its stored fingerprint and no re-index.
 *
 *   1 — (API only) private stopword list.
 *   2 — the shared RECALL_STOPWORDS; the analyzer moved into memory unchanged (MEM-G121).
 */
export const WEB_INDEX_TOKENIZER_VERSION = 2;

/**
 * The longest index term, in UTF-16 code units (`String.length`). The API stores terms in
 * `web_search_terms.term varchar(128)`; a code-unit cap is never looser than Postgres's
 * character count, so a kept term always fits. A longer term is dropped, not truncated.
 */
export const WEB_INDEX_MAX_TERM_LENGTH = 128;

/**
 * The web index's light suffix stemmer ("testing"/"tested" → "test", "batteries" → "battery").
 * Not {@link foldPlural}: its stem need not be a prefix of the word, because the web index
 * matches stored terms exactly rather than by `ILIKE` substring.
 */
function webIndexStem(term: string): string {
    if (term.length > 5 && term.endsWith('ing')) return term.slice(0, -3);
    if (term.length > 4 && (term.endsWith('ied') || term.endsWith('ies'))) return `${term.slice(0, -3)}y`;
    if (term.length > 4 && term.endsWith('ed')) return term.slice(0, -2);
    if (term.length > 4 && term.endsWith('es')) return term.slice(0, -2);
    if (term.length > 3 && term.endsWith('s') && !term.endsWith('ss')) return term.slice(0, -1);
    return term;
}

const WEB_INDEX_POLICY: ContentTokenPolicy = {
    normalization: 'lower-then-nfkc',
    wordRun: /[\p{L}\p{N}]+/gu,
    bigramUnspacedScripts: false,
    keepSingleDigit: false,
    stopwords: RECALL_STOPWORDS,
    stopwordAfterStem: false,
    stem: webIndexStem,
    maxTermLength: WEB_INDEX_MAX_TERM_LENGTH,
};

/**
 * The index terms of `text` for the persisted web-search index, in order and with repeats
 * (BM25 counts frequency). Use the SAME function for crawled pages and for queries. Its output
 * is part of stored data: see the identity notes at the top of this module before changing it.
 */
export function webIndexTokens(text: string): string[] {
    return analyzeContent(text, WEB_INDEX_POLICY);
}
