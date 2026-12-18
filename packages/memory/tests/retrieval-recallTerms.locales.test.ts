/**
 * tests/retrieval-recallTerms.locales.test.ts — Spanish, French and German function words in the
 * shared recall stopword set (MEM-G122), without changing how English queries tokenize.
 */

import { RECALL_STOPWORDS, contentTokens, foldPlural } from '../src/retrieval/recallTerms.js';
import { recallTokens } from '../src/evermind/recall.js';

describe('RECALL_STOPWORDS: Spanish', () => {
    test('drops the function words and keeps the content words', () => {
        expect(contentTokens('¿Cómo se configura la caché para los usuarios?')).toEqual(['configura', 'caché', 'usuario']);
    });

    test('drops accented words and their unaccented spelling', () => {
        expect(contentTokens('más rápido')).toEqual(['rápido']);
        expect(contentTokens('mas rápido')).toEqual(['rápido']);
        expect(contentTokens('también también tambien')).toEqual([]);
    });

    test('a stopword-only question has no content terms', () => {
        expect(contentTokens('¿Cuándo y dónde está?')).toEqual([]);
    });
});

describe('RECALL_STOPWORDS: French', () => {
    test('drops the function words and keeps the content words', () => {
        expect(contentTokens('Où sont les journaux dans le déploiement ?'))
            .toEqual(['journaux', 'déploiement']);
    });

    test('drops accented words and their unaccented spelling', () => {
        expect(contentTokens('après très été être')).toEqual([]);
        expect(contentTokens('apres tres etre')).toEqual([]);
    });

    test('regression: an NFD spelling of a stopword is dropped like the NFC one', () => {
        expect(contentTokens('Où sont les données'.normalize('NFD'))).toEqual(contentTokens('Où sont les données'.normalize('NFC')));
        expect(contentTokens('où être'.normalize('NFD'))).toEqual([]);
    });
});

describe('RECALL_STOPWORDS: German', () => {
    test('drops the function words and keeps the content words', () => {
        expect(contentTokens('Wie wird der Datenbankindex für den Mandanten migriert und nicht gelöscht?'))
            .toEqual(['datenbankindex', 'mandanten', 'migriert', 'gelöscht']);
    });

    test('drops umlaut and ß words whatever their case or normalisation', () => {
        expect(contentTokens('ÜBER DIESES SYSTEM'.normalize('NFD'))).toEqual(['system']);
        expect(contentTokens('daß dass DASS können müssen')).toEqual([]);
    });
});

describe('RECALL_STOPWORDS: Chinese needs no list', () => {
    test('regression: a Chinese query is still character bigrams', () => {
        expect(contentTokens('数据库迁移')).toEqual(['数据', '据库', '库迁', '迁移']);
    });
});

describe('RECALL_STOPWORDS: fold before stopword', () => {
    test('a plural whose folded form is a listed stopword is dropped', () => {
        // None of these is listed; each folds to one that is ("nuestros" → "nuestro", "seines" → "seine").
        for (const word of ['nuestros', 'nuestras', 'keines', 'seines']) expect(RECALL_STOPWORDS.has(word)).toBe(false);
        expect(contentTokens('nuestros nuestras keines seines')).toEqual([]);
    });

    test('every entry is in the NFKC-normalised, lowercase form contentTokens compares against', () => {
        for (const word of RECALL_STOPWORDS) expect(word).toBe(word.normalize('NFKC').toLowerCase());
    });
});

describe('RECALL_STOPWORDS: words left out of the other locales', () => {
    /**
     * Every word the locale lists leave out: English content words, the product's locale codes, well-known
     * technical acronyms and commands, and time zones (the list in src/retrieval/recallTerms.ts).
     */
    const EXCLUDED = [
        // Locale codes.
        'es', 'en', 'de', 'ja',
        'con', 'sin', 'son', 'hay', 'ha', 'os', 'era', 'todo', 'todos', 'sale', 'del', 'su', 'han', 'al', 'uno', 'mi',
        'est', 'cet', 'par', 'pour', 'car', 'ton', 'sans', 'plus', 'comment', 'meme', 'ai', 'pain', 'chat', 'place',
        'ses', 'des', 'sa', 'mon', 'aux', 'du', 'ou', 'au', 'pendant', 'ma', 'ta',
        // German "will" is not here: it was already an English stopword before MEM-G122.
        'die', 'dies', 'also', 'man', 'war', 'hat', 'bin', 'am', 'dir', 'mit', 'fast', 'fur', 'uber',
        'das', 'ist', 'er', 'im', 'ins',
    ];

    test('technical and locale-code questions keep them', () => {
        expect(contentTokens('AWS SES bounce')).toEqual(['aws', 'ses', 'bounce']);
        expect(contentTokens('de translations missing')).toEqual(['de', 'translation', 'missing']);
        expect(contentTokens('es and ja locale files')).toEqual(['es', 'ja', 'locale', 'file']);
        expect(contentTokens('deploy at 9 am IST or CET')).toEqual(['deploy', '9', 'am', 'ist', 'cet']);
        expect(contentTokens('python del statement and the ER diagram')).toEqual(['python', 'del', 'statement', 'er', 'diagram']);
        expect(contentTokens('su and du on the LDAP OU')).toEqual(['su', 'du', 'ldap', 'ou']);
    });

    test('none of them is a stopword', () => {
        for (const word of EXCLUDED) expect(RECALL_STOPWORDS.has(word)).toBe(false);
    });

    test('each is kept as a content term', () => {
        for (const word of EXCLUDED) expect(contentTokens(word)).toEqual([foldPlural(word)]);
    });

    test('their English plurals are kept too', () => {
        for (const word of ['cons', 'sins', 'eras', 'tons', 'hats', 'bins', 'todos']) expect(contentTokens(word)).toEqual([foldPlural(word)]);
    });

    test('English questions keep them', () => {
        expect(contentTokens('MIT license for the AI chat')).toEqual(['mit', 'license', 'ai', 'chat']);
        expect(contentTokens('pros and cons of the TODO list')).toEqual(['pro', 'con', 'todo', 'list']);
        expect(contentTokens('the process dies at 9 am EST')).toEqual(['process', 'die', '9', 'am', 'est']);
    });
});

describe('regression: English queries tokenize exactly as before MEM-G122', () => {
    test('contentTokens', () => {
        expect(contentTokens('What is the deploy window per tenant? A deploy')).toEqual(['deploy', 'window', 'tenant', 'deploy']);
        expect(contentTokens('Logs and invoices')).toEqual(['log', 'invoice']);
        expect(contentTokens('python 3')).toEqual(['python', '3']);
        expect(contentTokens('invoice pdf storage bucket tenant retention region encryption'))
            .toEqual(['invoice', 'pdf', 'storage', 'bucket', 'tenant', 'retention', 'region', 'encryption']);
    });

    test('Evermind recallTokens', () => {
        expect(recallTokens('How do I Fix the X bug in api_v2 logs?')).toEqual(['fix', 'bug', 'api_v2', 'logs']);
        expect(recallTokens('rate limit per tenant was raised')).toEqual(['rate', 'limit', 'tenant', 'raised']);
    });
});
