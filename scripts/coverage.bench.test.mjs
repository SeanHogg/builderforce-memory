import assert from 'node:assert/strict';
import { test } from 'node:test';
import { coversAll, loCoMoCases, splitGroups } from './coverage.bench.mjs';

test('a question counts only when every source is found in full, whatever the spacing', () => {
    assert.equal(coversAll(['Ann: I moved  to\nOslo', 'Bob: nice'], ['Ann: I moved to Oslo', 'Bob: nice']), true);
    assert.equal(coversAll(['Ann: I moved to Oslo'], ['Ann: I moved to Oslo', 'Bob: nice']), false);
    assert.equal(coversAll(['Ann: I moved'], ['Ann: I moved to Oslo']), false);
});

test('LoCoMo leaves out adversarial questions and those with missing or unknown evidence', () => {
    const ask = (question, category, evidence) => ({ question, category, evidence });
    const [[id, sessions, questions]] = loCoMoCases([{
        sample_id: 'c1',
        conversation: {
            speaker_a: 'Ann', session_1_date_time: '1:56 pm on 8 May, 2023',
            session_1: [{ speaker: 'Ann', dia_id: 'D1:1', text: 'Look', blip_caption: 'a cat' }, { speaker: 'Bob', dia_id: 'D1:2', text: 'Nice' }],
        },
        qa: [ask(' Both? ', 1, ['D1:1; D1:2', 'D1:1']), ask('Trap?', 5, ['D1:1']), ask('None?', 2), ask('Unknown?', 2, ['D1:1', 'D9:9'])],
    }]);
    assert.equal(id, 'c1');
    assert.deepEqual(sessions[0][1][0], { content: 'Ann: Look [shares an image: a cat]', role: 'user', timestamp: Date.UTC(2023, 4, 8, 13, 56) });
    assert.deepEqual(questions, [['c1:0', 'Both?', ['Ann: Look [shares an image: a cat]', 'Bob: Nice']]]);
});

test('dev and test share no group and together are all of them, in order', () => {
    const groups = ['a', 'b', 'c', 'd', 'e'];
    assert.deepEqual(splitGroups(groups, 'dev'), ['a', 'c', 'e']);
    assert.deepEqual(splitGroups(groups, 'test'), ['b', 'd']);
    assert.deepEqual(splitGroups(groups, 'all'), groups);
    assert.throws(() => splitGroups(groups, 'train'), /--split must be one of/);
});
