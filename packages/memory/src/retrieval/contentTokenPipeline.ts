/**
 * The ONE content-token pipeline behind every prose analyzer of `./retrieval` (MEM-G121).
 *
 *   normalise → split into word runs → segment a run → admit a word (length) → drop a raw
 *   stopword → stem → optionally drop a stemmed stopword → drop an over-long term
 *
 * The analyzers differ only in the policy decisions recorded in a {@link ContentTokenPolicy},
 * never in a second copy of the loop: `contentTokens` (recall, `recallTerms.ts`) and
 * `webIndexTokens` (the persisted web-search index, `webIndexTerms.ts`) are each one policy
 * value over {@link analyzeContent}.
 *
 * Internal: the policy type is not exported from `./retrieval`, so a caller picks a named
 * analyzer and cannot assemble a new one whose terms nobody has fingerprinted.
 *
 * Pure and dependency-free: safe in a Worker, in Node, and in a browser bundle.
 */

/** The order of the two text folds. They do not commute (e.g. "ℌ" has no lowercase but NFKC-folds to "H"). */
export type ContentNormalization = 'nfkc-then-lower' | 'lower-then-nfkc';

/** Every decision on which two analyzers may differ. */
export interface ContentTokenPolicy {
    readonly normalization: ContentNormalization;
    /** Global (`gu`) regex matching one word run. */
    readonly wordRun: RegExp;
    /**
     * `true`: a run is split into its Han/Hiragana/Katakana and other segments, and an unspaced
     * segment becomes overlapping character bigrams. `false`: the whole run is one word.
     */
    readonly bigramUnspacedScripts: boolean;
    /** A word of fewer than 2 code points is dropped; `true` keeps it when it is all digits ("python 3"). */
    readonly keepSingleDigit: boolean;
    /** The stopword set, compared against the normalised word. */
    readonly stopwords: ReadonlySet<string>;
    /** `true`: a word whose STEMMED form is a stopword is dropped too ("uses" → "use"). */
    readonly stopwordAfterStem: boolean;
    /** The stemmer applied to every admitted word. */
    readonly stem: (word: string) => string;
    /** The largest stored term, in UTF-16 code units (`String.length`); a longer one is dropped. */
    readonly maxTermLength: number;
}

/** A run made only of digits. */
const NUMBER = /^\p{N}+$/u;
/**
 * Scripts written without spaces between words. Script_Extensions, not Script, so the
 * characters those scripts share (the long-vowel mark ー, the iteration mark 々) stay
 * inside the run instead of splitting it.
 */
const UNSPACED = /[\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]+/u;
/** A word run split into its unspaced-script and spaced-script segments. */
const SEGMENT = /[\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]+|[^\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]+/gu;

function normalize(text: string, order: ContentNormalization): string {
    return order === 'nfkc-then-lower' ? text.normalize('NFKC').toLowerCase() : text.toLowerCase().normalize('NFKC');
}

/** An unspaced-script segment as overlapping character bigrams (a lone character is its own term). */
function bigrams(segment: string): string[] {
    const chars = [...segment];
    if (chars.length === 1) return chars;
    const out: string[] = [];
    for (let i = 0; i + 1 < chars.length; i++) out.push(chars[i]! + chars[i + 1]!);
    return out;
}

/** A spaced word as its term, or null when it is too short, a stopword, or too long to store. */
function wordTerm(word: string, policy: ContentTokenPolicy): string | null {
    if ([...word].length < 2 && !(policy.keepSingleDigit && NUMBER.test(word))) return null;
    if (policy.stopwords.has(word)) return null;
    const term = policy.stem(word);
    if (policy.stopwordAfterStem && policy.stopwords.has(term)) return null;
    return term.length > policy.maxTermLength ? null : term;
}

/** Every term of `text` under `policy`, in order and with repeats (BM25 counts frequency). */
export function analyzeContent(text: string, policy: ContentTokenPolicy): string[] {
    const out: string[] = [];
    for (const run of normalize(text, policy.normalization).match(policy.wordRun) ?? []) {
        const segments = policy.bigramUnspacedScripts ? run.match(SEGMENT) ?? [] : [run];
        for (const segment of segments) {
            if (policy.bigramUnspacedScripts && UNSPACED.test(segment)) {
                out.push(...bigrams(segment));
                continue;
            }
            const term = wordTerm(segment, policy);
            if (term !== null) out.push(term);
        }
    }
    return out;
}
