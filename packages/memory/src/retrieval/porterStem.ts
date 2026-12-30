/**
 * porterStem.ts — the classic Porter (1980) English stemmer, written from the published rules.
 *
 * Only plain lowercase English-looking words are touched: anything with a digit, an accent or
 * another script is returned as is, so identifiers and other languages keep their exact terms.
 *
 * Not `webIndexStem`: that one's output is part of stored indexes and may not change. This one
 * is applied to queries and facts at recall time and is never stored.
 *
 * Pure and zero-dependency.
 */

const STEMMABLE = /^[a-z]{3,}$/;

const CONSONANT = '(?:[^aeiouy]|(?<![^aeiou])y|^y)';
const VOWEL = '(?:[aeiou]|(?<=[^aeiou])y)';
/** Porter's measure m: how many vowel-run + consonant-run pairs a stem holds. */
const VOWEL_CONSONANT = new RegExp(`${VOWEL}+${CONSONANT}+`, 'g');
const HAS_VOWEL = new RegExp(VOWEL);
/** Porter's *o: consonant, vowel, consonant, where the last is not w, x or y. */
const ENDS_SHORT = new RegExp(`${CONSONANT}${VOWEL}[^aeiouwxy]$`);
const DOUBLE_CONSONANT = /([^aeiouylsz])\1$/;

const measure = (stem: string): number => stem.match(VOWEL_CONSONANT)?.length ?? 0;

type SuffixRule = readonly [suffix: string, replacement: string];

/** Steps 2 and 3: applied when the stem left has m > 0. Longest suffix first where they overlap. */
const DERIVATIONAL: readonly (readonly SuffixRule[])[] = [
    [
        ['ational', 'ate'], ['ization', 'ize'], ['iveness', 'ive'], ['fulness', 'ful'], ['ousness', 'ous'],
        ['tional', 'tion'], ['biliti', 'ble'], ['entli', 'ent'], ['ousli', 'ous'], ['ation', 'ate'],
        ['alism', 'al'], ['aliti', 'al'], ['iviti', 'ive'], ['enci', 'ence'], ['anci', 'ance'],
        ['izer', 'ize'], ['abli', 'able'], ['alli', 'al'], ['ator', 'ate'], ['eli', 'e'],
    ],
    [
        ['icate', 'ic'], ['ative', ''], ['alize', 'al'], ['iciti', 'ic'], ['ical', 'ic'], ['ful', ''], ['ness', ''],
    ],
];

/** Step 4: dropped when the stem left has m > 1. */
const RESIDUAL = [
    'ement', 'ance', 'ence', 'able', 'ible', 'ment', 'ant', 'ent', 'ion', 'ism', 'ate', 'iti', 'ous', 'ive', 'ize',
    'al', 'er', 'ic', 'ou',
];

function stripPlural(word: string): string {
    if (word.endsWith('sses') || word.endsWith('ies')) return word.slice(0, -2);
    return word.endsWith('s') && !word.endsWith('ss') ? word.slice(0, -1) : word;
}

function stripPastAndGerund(word: string): string {
    if (word.endsWith('eed')) return measure(word.slice(0, -3)) > 0 ? word.slice(0, -1) : word;
    const suffix = ['ed', 'ing'].find((s) => word.endsWith(s));
    const stem = suffix && word.slice(0, -suffix.length);
    if (!stem || !HAS_VOWEL.test(stem)) return word;
    if (/(?:at|bl|iz)$/.test(stem)) return `${stem}e`;
    if (DOUBLE_CONSONANT.test(stem)) return stem.slice(0, -1);
    return measure(stem) === 1 && ENDS_SHORT.test(stem) ? `${stem}e` : stem;
}

function applyFirst(word: string, rules: readonly SuffixRule[]): string {
    const rule = rules.find(([suffix]) => word.endsWith(suffix));
    if (!rule) return word;
    const stem = word.slice(0, -rule[0].length);
    return measure(stem) > 0 ? stem + rule[1] : word;
}

function stripResidual(word: string): string {
    const suffix = RESIDUAL.find((s) => word.endsWith(s));
    if (!suffix) return word;
    const stem = word.slice(0, -suffix.length);
    return measure(stem) > 1 && (suffix !== 'ion' || /[st]$/.test(stem)) ? stem : word;
}

function tidyEnding(word: string): string {
    let out = word;
    if (out.endsWith('e')) {
        const stem = out.slice(0, -1), m = measure(stem);
        if (m > 1 || (m === 1 && !ENDS_SHORT.test(stem))) out = stem;
    }
    return out.endsWith('ll') && measure(out) > 1 ? out.slice(0, -1) : out;
}

/** The Porter stem of a lowercase English word; any other string is returned unchanged. */
export function porterStem(word: string): string {
    if (!STEMMABLE.test(word)) return word;
    let out = stripPastAndGerund(stripPlural(word));
    if (out.endsWith('y') && HAS_VOWEL.test(out.slice(0, -1))) out = `${out.slice(0, -1)}i`;
    for (const rules of DERIVATIONAL) out = applyFirst(out, rules);
    return tidyEnding(stripResidual(out));
}
