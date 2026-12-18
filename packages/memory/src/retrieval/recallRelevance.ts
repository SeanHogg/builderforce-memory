/**
 * The recall relevance floor: the ONE rule for whether a recalled candidate is relevant at all
 * (MEM-G001, shared for MEM-G125). Pure and deterministic, no LLM.
 *
 * A candidate is kept when its vector score reaches {@link RECALL_RELEVANCE_FLOORS}.vector OR it
 * mentions enough of the query's distinct content terms ({@link requiredTermMatches}). So a
 * question nothing answers recalls nothing, not the top n. An empty recall is a valid answer.
 * A query with no content terms (blank, only stopwords or one-character noise) is a listing ("most
 * important first"), not a question: {@link filterRelevant} keeps every candidate for it
 * ({@link isListingQuery}). The floor itself ({@link relevancePredicate}) does not apply that rule.
 *
 * This is the decision logic of the Builderforce API's `recallRelevance.ts`, moved here so every
 * host applies the same floor, offline VS Code recall included. Ranking (BM25 and the fusion of
 * the arms) stays with each host: this module only says which candidates clear the floor.
 *
 * Pure and dependency-free: safe in a Worker, in Node, and in a browser bundle.
 */
import { contentTokens } from './recallTerms.js';

/**
 * The relevance floor. A candidate is recalled only when `vectorScore >= vector` OR it mentions
 * at least {@link requiredTermMatches} of the query's distinct content terms:
 * `ceil(coverage × terms)`, capped at `maxRequiredTerms` so a long question is not held to
 * mentioning half of a dozen words.
 *
 * Coverage was tuned on the MEM-01 recall eval (fixture v1, k = 5), swept over
 * {0, 0.25, 0.34, 0.4, 0.5, 0.6, 0.67, 0.75}: 0.5 took lexical nDCG@5 0.0459 → 0.8579 and
 * no-answer accuracy 0 → 0.75. Coverage 0 (no floor) scores nDCG ≈ 0.89–0.93 but no-answer 0;
 * 0.6 lifts no-answer to 0.875 but drops nDCG to 0.68.
 *
 * The vector floor is DELIBERATELY CONSERVATIVE (0.3) pending a production measurement: the
 * eval's sweep ran on a bag-of-words stand-in embedder, and on a real embedder a paraphrase that
 * shares no words with the question can score well below 0.5.
 */
export const RECALL_RELEVANCE_FLOORS = {
    vector: 0.3,
    coverage: 0.5,
    maxRequiredTerms: 3,
} as const;

/** The floors {@link clearsRelevanceFloor} applies; {@link RECALL_RELEVANCE_FLOORS} by default. */
export interface RelevanceFloors {
    readonly vector: number;
    readonly coverage: number;
    readonly maxRequiredTerms: number;
}

/** At most this many distinct query terms count, so a pasted paragraph is judged on its first words. */
export const RECALL_MAX_QUERY_TERMS = 12;

/** Query terms this short match whole words only: as a substring, "id" or "db" would match inside unrelated words. */
const MIN_SUBSTRING_TERM = 3;

/** The distinct {@link contentTokens} of a query, in order, capped at {@link RECALL_MAX_QUERY_TERMS}. */
export function recallQueryTerms(query: string): string[] {
    return [...new Set(contentTokens(query))].slice(0, RECALL_MAX_QUERY_TERMS);
}

/** How many of `terms` the text mentions (see {@link termMatches}). */
function countMatches(terms: readonly string[], text: string): number {
    const haystack = text.normalize('NFKC').toLowerCase();
    let words: Set<string> | undefined;
    const mentions = (term: string): boolean => {
        if ([...term].length >= MIN_SUBSTRING_TERM) return haystack.includes(term);
        words ??= new Set(contentTokens(haystack));
        return words.has(term);
    };
    return terms.filter(mentions).length;
}

/**
 * How many of the query's distinct content terms `text` mentions. The text is NFKC-normalised and
 * lowercased. A term of three or more characters counts when it is a substring (the same test as a
 * lexical arm's `ILIKE '%term%'`, so "deploy" covers "deploys"). A shorter term ("id", "3", a CJK
 * bigram) counts only as a whole term of the text's own {@link contentTokens}. `total` is 0 when
 * the query has no content terms.
 */
export function termMatches(query: string, text: string): { matched: number; total: number } {
    const terms = recallQueryTerms(query);
    if (terms.length === 0) return { matched: 0, total: 0 };
    return { matched: countMatches(terms, text), total: terms.length };
}

/** The term matches a candidate needs: `ceil(coverage × total)`, at most `maxRequiredTerms`. 0 terms → unreachable. */
export function requiredTermMatches(total: number, floors: RelevanceFloors = RECALL_RELEVANCE_FLOORS): number {
    if (total <= 0) return Number.POSITIVE_INFINITY;
    return Math.min(Math.ceil(floors.coverage * total), floors.maxRequiredTerms);
}

/** Whether a candidate clears the floors: its vector score reaches `vector`, or its term matches reach {@link requiredTermMatches}. */
export function clearsRelevanceFloor(
    candidate: { vectorScore: number; matched: number; total: number },
    floors: RelevanceFloors = RECALL_RELEVANCE_FLOORS,
): boolean {
    return candidate.vectorScore >= floors.vector || candidate.matched >= requiredTermMatches(candidate.total, floors);
}

/** How the floor reads a caller's row: the text it is judged on, and its vector score (none → 0, a lexical-only hit). */
export interface RelevanceAccessors<T> {
    text: (row: T) => string;
    vector?: (row: T) => number | undefined;
}

/**
 * Whether `query` is a listing rather than a question: it has no content terms (blank, or only
 * stopwords and one-character noise). A caller lists such a query ("most important first") instead
 * of applying the floor — {@link filterRelevant} does.
 */
export function isListingQuery(query: string): boolean {
    return recallQueryTerms(query).length === 0;
}

/**
 * The floor alone, as a predicate over the caller's rows, with the query's terms worked out once:
 * {@link clearsRelevanceFloor} of the row's vector score and {@link termMatches}. It does NOT apply
 * the listing rule: for a query with no content terms no term count can be met, so only a row whose
 * vector score reaches the floor passes (as in the API's `judgeRecallRelevance(...).clears`).
 */
export function relevancePredicate<T>(
    query: string,
    accessors: RelevanceAccessors<T>,
    floors: RelevanceFloors = RECALL_RELEVANCE_FLOORS,
): (row: T) => boolean {
    const terms = recallQueryTerms(query);
    return (row) => clearsRelevanceFloor({
        vectorScore: accessors.vector?.(row) ?? 0,
        matched: terms.length === 0 ? 0 : countMatches(terms, accessors.text(row)),
        total: terms.length,
    }, floors);
}

/**
 * The rows a recall keeps, in their given order. A listing query ({@link isListingQuery}) keeps every
 * row; any other query keeps the rows that clear the floor ({@link relevancePredicate}).
 */
export function filterRelevant<T>(
    query: string,
    rows: readonly T[],
    accessors: RelevanceAccessors<T>,
    floors: RelevanceFloors = RECALL_RELEVANCE_FLOORS,
): T[] {
    if (isListingQuery(query)) return [...rows];
    return rows.filter(relevancePredicate(query, accessors, floors));
}
