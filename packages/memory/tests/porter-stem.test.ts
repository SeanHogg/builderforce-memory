/** tests/porter-stem.test.ts — the English stemmer, and the recall terms built on it. */

import { porterStem } from '../src/retrieval/porterStem.js';
import { stemmedTokens } from '../src/retrieval/recallTerms.js';

test.each([
    ['caresses', 'caress'], ['ponies', 'poni'], ['hopping', 'hop'], ['filing', 'file'], ['falling', 'fall'],
    ['agreed', 'agre'], ['conflated', 'conflat'], ['happy', 'happi'], ['sky', 'sky'], ['relational', 'relat'],
    ['generalizations', 'gener'], ['adoption', 'adopt'], ['controll', 'control'],
])('stems %s to %s', (word, stem) => {
    expect(porterStem(word)).toBe(stem);
});

test.each(['node18', 'größe', 'is', 'Moved', ''])('leaves %p as it is', (word) => {
    expect(porterStem(word)).toBe(word);
});

test('word forms share a term, and a folded stopword is still dropped', () => {
    expect(stemmedTokens('moved')).toEqual(stemmedTokens('moving'));
    expect(stemmedTokens('Ann uses the painting')).toEqual(['ann', 'paint']);
});
