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
 * The tokenizing loop itself is the shared pipeline in `contentTokenPipeline.ts` (MEM-G121);
 * this module owns only the recall policy over it.
 *
 * Pure and dependency-free: safe in a Worker, in Node, and in a browser bundle.
 */

import { analyzeContent, type ContentTokenPolicy } from './contentTokenPipeline.js';
import { porterStem } from './porterStem.js';

/** English function words plus the code-question filler ("use", "need"). */
const ENGLISH_STOPWORDS = [
    'the', 'a', 'an', 'and', 'or', 'to', 'of', 'in', 'on', 'for', 'with', 'is', 'are',
    'be', 'as', 'at', 'by', 'it', 'this', 'that', 'from', 'you', 'your', 'i', 'we',
    'they', 'he', 'she', 'can', 'will', 'how', 'do', 'does', 'what', 'why', 'when',
    'which', 'use', 'using', 'used', 'please', 'need', 'want', 'me', 'my', 'so', 'if',
    'per', 'was', 'were', 'been', 'being', 'has', 'have', 'had', 'did', 'about', 'into',
    'our', 'their', 'its', 'there', 'than', 'then', 'who', 'where', 'should', 'would',
    'could', 'but', 'these', 'those', 'not', 'no',
];

/*
 * The Spanish, French and German lists below (MEM-G122) hold closed-class words only: articles,
 * prepositions, pronouns, conjunctions, auxiliaries and the common adverbs. Single letters ("y",
 * "o", "à", "a") are left out because contentTokens drops every one-letter word anyway. Accented
 * words are listed as contentTokens produces them (NFKC, lowercased: "más", "über", "daß"), and
 * the unaccented spelling a user types is listed too where it is not an English word ("mas",
 * "tambien", "apres").
 *
 * The SET IS MERGED with English. The policy for a word that is also used in English:
 *   - LEFT OUT (it stays a content term) when it is an English content word, a locale code the product
 *     ships, a well-known technical acronym or command, or a time zone. A stopword also drops its "-s"
 *     plural through foldPlural, so a word is left out when its "-s" form is an English word too ("con"
 *     would drop "cons", "todo" "todos").
 *   - KEPT (dropped as a stopword) when it is one of its language's core function words and the English
 *     use is rare; those are listed below with the collision accepted.
 * Left out on purpose:
 *   Locale codes: es, en, de, ja.
 *   Spanish: con (cons), sin (sin, sine), son, hay, ha (HA), os (OS), era (eras), todo / todos (TODO), sale,
 *            del (Python del, the Del key), su (Unix su), han (the Han script), al, uno, mi.
 *   French:  est (EST time zone), cet (CET time zone), par, pour, car, ton (tons), son, sans (sans-serif),
 *            plus, comment, meme, ai (AI), pain, chat, place, ses (AWS SES), des (DES), sa, mon, aux, du (Unix
 *            du), ou (LDAP OU), au, pendant, ma, ta.
 *   German:  die (dies), dies, also, man, war, hat (hats), bin (bins), am (9 am), dir (directory),
 *            mit (MIT licence), fast, fur (für is listed), uber (über is listed), das (DAS), ist (IST time
 *            zone), er (ER diagram), im, ins.
 * Kept on purpose, with the collision accepted: la (LA), le, un (UN), um, et (ET), il, ce (CE marking),
 * si (SI units), ni, se, den (a den), para, tout (to tout), los (LOS), mes (MES), esa (ESA), aus (AUS),
 * als (ALS).
 */

/** Spanish function words (MEM-G122). */
const SPANISH_STOPWORDS = [
    'el', 'la', 'los', 'las', 'lo', 'un', 'una', 'unos', 'unas',
    'por', 'para', 'sobre', 'entre', 'hasta', 'desde', 'hacia', 'contra', 'según', 'segun',
    'pero', 'ni', 'que', 'qué', 'quien', 'quién', 'quienes', 'cual', 'cuál', 'cuales',
    'cuando', 'cuándo', 'como', 'cómo', 'donde', 'dónde', 'porque',
    'ser', 'está', 'esta', 'están', 'estan', 'estar', 'estoy', 'eran', 'fue', 'fueron',
    'haber', 'había', 'habia', 'he',
    'yo', 'tú', 'tu', 'él', 'ella', 'ellos', 'ellas', 'nosotros', 'nosotras', 'vosotros', 'usted', 'ustedes',
    'te', 'se', 'nos', 'le', 'les', 'mis', 'tus', 'sus', 'nuestro', 'nuestra',
    'este', 'estos', 'estas', 'ese', 'esa', 'esos', 'esas', 'eso', 'esto', 'aquel', 'aquella',
    'muy', 'más', 'mas', 'también', 'tambien', 'sí', 'si', 'ya', 'aquí', 'aqui', 'allí', 'alli',
];

/** French function words (MEM-G122). */
const FRENCH_STOPWORDS = [
    'le', 'la', 'les', 'un', 'une',
    'et', 'où', 'mais', 'donc', 'ni', 'que', 'qui', 'quoi', 'dont', 'si', 'quand', 'pourquoi',
    'quel', 'quelle', 'quels', 'quelles', 'comme',
    'ce', 'cette', 'ces', 'ceci', 'cela', 'ça', 'celui', 'celle', 'celles', 'ceux',
    'il', 'ils', 'elle', 'elles', 'je', 'tu', 'nous', 'vous', 'lui', 'eux', 'moi', 'toi', 'se', 'ne', 'pas',
    'leur', 'leurs', 'mes', 'tes', 'notre', 'nos', 'votre', 'vos',
    'dans', 'sur', 'sous', 'avec', 'entre', 'chez', 'vers', 'depuis', 'avant', 'après', 'apres',
    'sont', 'être', 'etre', 'été', 'était', 'etait', 'ont', 'avons', 'avez', 'avoir',
    'très', 'tres', 'aussi', 'tout', 'tous', 'toute', 'toutes', 'même', 'ici', 'là',
];

/** German function words (MEM-G122). */
const GERMAN_STOPWORDS = [
    'der', 'den', 'dem', 'ein', 'eine', 'einen', 'einem', 'einer', 'eines',
    'und', 'oder', 'aber', 'sondern', 'denn', 'dass', 'daß', 'weil', 'wenn', 'ob', 'als',
    'wie', 'wo', 'wer', 'wann', 'warum', 'welche', 'welcher', 'welches',
    'von', 'zu', 'zum', 'zur', 'auf', 'aus', 'bei', 'nach', 'über', 'unter', 'vor',
    'durch', 'für', 'gegen', 'ohne', 'um', 'bis', 'seit', 'zwischen',
    'ich', 'sie', 'wir', 'ihr', 'mich', 'mir', 'dich', 'sich', 'uns', 'euch',
    'ihm', 'ihn', 'ihnen', 'mein', 'meine', 'dein', 'deine', 'sein', 'seine', 'ihre', 'unser', 'unsere',
    'kein', 'keine', 'nicht', 'nur', 'noch', 'schon', 'sehr', 'auch', 'hier', 'dort', 'dann', 'doch', 'jetzt', 'nein',
    'sind', 'bist', 'waren', 'wird', 'werden', 'wurde', 'wurden', 'habe', 'haben', 'hatte', 'hatten',
    'kann', 'können', 'konnen', 'muss', 'müssen', 'mussen', 'soll', 'sollte',
    'diese', 'dieser', 'dieses', 'diesem', 'diesen', 'alle', 'alles', 'etwas',
];

/**
 * Function words recall never keys on: English (plus the code-question filler "use", "need"),
 * Spanish, French and German — four of the five product locales. Chinese needs no list: it is
 * tokenized as character bigrams. One merged set, so a mixed-language question needs no locale.
 * Each entry is NFKC-normalised, the form contentTokens compares against.
 */
export const RECALL_STOPWORDS: ReadonlySet<string> = new Set(
    [...ENGLISH_STOPWORDS, ...SPANISH_STOPWORDS, ...FRENCH_STOPWORDS, ...GERMAN_STOPWORDS].map((w) => w.normalize('NFKC')),
);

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

/**
 * The recall analyzer's policy over the shared pipeline ({@link analyzeContent}): NFKC then
 * lowercase; runs of Unicode letters, combining marks and digits (marks keep Devanagari, Thai, …
 * words whole); Chinese/Japanese as bigrams; a lone digit kept; a word dropped when it OR its
 * plural-folded form is a stopword; no length cap (recall terms are never stored).
 */
const RECALL_POLICY: ContentTokenPolicy = {
    normalization: 'nfkc-then-lower',
    wordRun: /[\p{L}\p{M}\p{N}]+/gu,
    bigramUnspacedScripts: true,
    keepSingleDigit: true,
    stopwords: RECALL_STOPWORDS,
    stopwordAfterStem: true,
    stem: foldPlural,
    maxTermLength: Number.POSITIVE_INFINITY,
};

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
    return analyzeContent(text, RECALL_POLICY);
}

/** {@link RECALL_POLICY} with English stemming in place of the plural fold. */
const STEMMED_POLICY: ContentTokenPolicy = {
    ...RECALL_POLICY,
    // A folded stopword ("uses") is returned as is, so the pipeline still drops it.
    stem: (word) => {
        const folded = foldPlural(word);
        return RECALL_STOPWORDS.has(folded) ? folded : porterStem(word);
    },
};

/**
 * {@link contentTokens} with English word forms joined ("moved", "moving" → "move"). For scoring
 * in memory only: a stem is not always a prefix of its word, so an `ILIKE` match cannot use it.
 */
export function stemmedTokens(text: string): string[] {
    return analyzeContent(text, STEMMED_POLICY);
}
