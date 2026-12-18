/**
 * The content terms of recall text — the ONE stopword list and the ONE prose tokenizer
 * every lexical recall keys on (MEM-G001).
 *
 * A recall question's function words ("what", "is", "the", "per") match nearly every
 * stored fact, so a lexical arm that keeps them returns unrelated facts for any question.
 * This module owns which words are function words ({@link RECALL_STOPWORDS}) and how prose
 * becomes terms ({@link contentTokens}). The Evermind recall rules (`evermind/recall.ts`),
 * the Builderforce API's memory recall, its eval scorer and the cloud repo map all read
 * these, rather than each keeping a list that drifts.
 *
 * Pure and dependency-free: safe in a Worker, in Node, and in a browser bundle.
 */

/** Function words recall never keys on: English plus the code-question filler ("use", "need"). */
export const RECALL_STOPWORDS: ReadonlySet<string> = new Set([
    'the', 'a', 'an', 'and', 'or', 'to', 'of', 'in', 'on', 'for', 'with', 'is', 'are',
    'be', 'as', 'at', 'by', 'it', 'this', 'that', 'from', 'you', 'your', 'i', 'we',
    'they', 'he', 'she', 'can', 'will', 'how', 'do', 'does', 'what', 'why', 'when',
    'which', 'use', 'using', 'used', 'please', 'need', 'want', 'me', 'my', 'so', 'if',
    'per', 'was', 'were', 'been', 'being', 'has', 'have', 'had', 'did', 'about', 'into',
    'our', 'their', 'its', 'there', 'than', 'then', 'who', 'where', 'should', 'would',
    'could', 'but', 'these', 'those', 'not', 'no',
]);

/**
 * Fold a plural to its singular stem by dropping one trailing "s" ("logs" → "log",
 * "invoices" → "invoice"), so a question in the plural matches a fact in the singular.
 * Kept as they are: words of three letters or fewer, and words ending in "-ss" ("access"),
 * "-us" ("status", "bus") or "-is" ("analysis", "this"), which are not plurals. The
 * stem is a prefix of the original, so a substring (`ILIKE '%stem%'`) match still finds
 * both forms.
 *
 * Known collision, accepted: a singular that happens to end in "s" folds too ("news" →
 * "new"). A suffix rule cannot tell those apart without a dictionary.
 */
export function foldPlural(word: string): string {
    return word.length > 3 && word.endsWith('s') && !/(?:ss|us|is)$/.test(word) ? word.slice(0, -1) : word;
}

/** Runs of Unicode letters, combining marks and digits — the words of any script (marks keep Devanagari, Thai, … words whole). */
const WORD_RUN = /[\p{L}\p{M}\p{N}]+/gu;
/** A run made only of digits: kept even at one character ("python 3"). */
const NUMBER = /^\p{N}+$/u;
/**
 * Scripts written without spaces between words. Script_Extensions, not Script, so the
 * characters those scripts share (the long-vowel mark ー, the iteration mark 々) stay
 * inside the run instead of splitting it.
 */
const UNSPACED = /[\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]+/u;
/** A word run split into its unspaced-script and spaced-script segments. */
const SEGMENT = /[\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]+|[^\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]+/gu;

/** An unspaced-script segment as overlapping character bigrams (a lone character is its own term). */
function bigrams(segment: string): string[] {
    const chars = [...segment];
    if (chars.length === 1) return chars;
    const out: string[] = [];
    for (let i = 0; i + 1 < chars.length; i++) out.push(chars[i]! + chars[i + 1]!);
    return out;
}

/** A spaced-script word as its term, or null when it is noise or a stopword (raw or folded). */
function wordTerm(word: string): string | null {
    if ([...word].length < 2 && !NUMBER.test(word)) return null;
    const folded = foldPlural(word);
    return RECALL_STOPWORDS.has(word) || RECALL_STOPWORDS.has(folded) ? null : folded;
}

/**
 * Every content term of `text`, in order and with repeats (so BM25 can count frequency).
 *
 * The text is NFKC-normalised (so NFD and NFC spellings, and full-width forms, give the same
 * terms) and lowercased, then split into Unicode letter/mark/digit runs, so a Cyrillic,
 * Greek or Devanagari query keeps its words. Chinese and Japanese, which do not separate
 * words with spaces, become overlapping character bigrams. Korean is written with spaces,
 * so a Hangul word is kept whole like any other spaced word. A spaced word is
 * plural-folded ({@link foldPlural}) and dropped when it, or its folded form, is in
 * {@link RECALL_STOPWORDS}, or when it is one character that is not a digit. Use the SAME
 * function for queries and documents.
 */
export function contentTokens(text: string): string[] {
    const out: string[] = [];
    for (const run of text.normalize('NFKC').toLowerCase().match(WORD_RUN) ?? []) {
        for (const segment of run.match(SEGMENT) ?? []) {
            if (UNSPACED.test(segment)) {
                out.push(...bigrams(segment));
            } else {
                const term = wordTerm(segment);
                if (term !== null) out.push(term);
            }
        }
    }
    return out;
}
