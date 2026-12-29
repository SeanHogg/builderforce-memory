/** tests/time-window.test.ts — the period a question asks about, and how it ranks. */

import { hybridRetrieve, parseTimeWindow } from '../src/retrieval/index.js';

// A Wednesday.
const NOW = Date.UTC(2024, 0, 10, 15, 30);
const day = (y: number, m: number, d: number) => Date.UTC(y, m - 1, d);

describe('parseTimeWindow', () => {
    it.each([
        ['what did I do today', day(2024, 1, 10), day(2024, 1, 11)],
        ['Yesterday?', day(2024, 1, 9), day(2024, 1, 10)],
        ['this week', day(2024, 1, 8), day(2024, 1, 15)],
        ['what happened last week', day(2024, 1, 1), day(2024, 1, 8)],
        ['this month', day(2024, 1, 1), day(2024, 2, 1)],
        ['last month', day(2023, 12, 1), day(2024, 1, 1)],
        ['this year', day(2024, 1, 1), day(2025, 1, 1)],
        ['last year', day(2023, 1, 1), day(2024, 1, 1)],
        ['in the last 3 days', NOW - 3 * 86_400_000, NOW + 1],
        ['the past two weeks', NOW - 14 * 86_400_000, NOW + 1],
        ['last 2 months', Date.UTC(2023, 10, 10, 15, 30), NOW + 1],
        ['2 days ago', day(2024, 1, 8), day(2024, 1, 9)],
        ['a week ago', day(2024, 1, 1), day(2024, 1, 8)],
        ['two months ago', day(2023, 11, 1), day(2023, 12, 1)],
        ['a year ago', day(2023, 1, 1), day(2024, 1, 1)],
        ['on 2023-12-31', day(2023, 12, 31), day(2024, 1, 1)],
        ['at 2023-12-31T10:00:00Z', day(2023, 12, 31), day(2024, 1, 1)],
        ['in 2023-04', day(2023, 4, 1), day(2023, 5, 1)],
        ['since 2023-12', day(2023, 12, 1), Infinity],
        ['in March 2024', day(2024, 3, 1), day(2024, 4, 1)],
        ['Dec. 2023', day(2023, 12, 1), day(2024, 1, 1)],
        ['on March 5th, 2024', day(2024, 3, 5), day(2024, 3, 6)],
        ['on 5 March 2024', day(2024, 3, 5), day(2024, 3, 6)],
        ['in 2023', day(2023, 1, 1), day(2024, 1, 1)],
        ['during 2023', day(2023, 1, 1), day(2024, 1, 1)],
        ['since 2023', day(2023, 1, 1), Infinity],
        ['after 2023', day(2024, 1, 1), Infinity],
        ['before 2023', -Infinity, day(2023, 1, 1)],
        ['since 2023-06-01', day(2023, 6, 1), Infinity],
        ['before March 2023', -Infinity, day(2023, 3, 1)],
        ['since last week', day(2024, 1, 1), Infinity],
    ])('%s', (query, from, to) => {
        expect(parseTimeWindow(query, NOW)).toEqual({ from, to });
    });

    it.each(['error 2023', 'port 2024 is taken', 'what is the plan', 'on 2024-02-31', 'before 2024-02-31', 'in 2024-13', 'mayor of Rome', 'the last word'])('no period in "%s"', (query) => {
        expect(parseTimeWindow(query, NOW)).toBeNull();
    });

    it('clamps to the last day of a shorter month', () => {
        expect(parseTimeWindow('last 1 month', Date.UTC(2024, 2, 31, 12))!.from).toBe(Date.UTC(2024, 2, 1) - 1);
    });
});

describe('timeAware ranking', () => {
    const facts = [
        { id: 'a-new', text: 'release notes', timestamp: day(2024, 1, 9) },
        { id: 'b-old', text: 'release notes', timestamp: day(2023, 3, 5) },
    ];
    const rank = (opts: object) => hybridRetrieve({ text: 'release notes in March 2023' }, facts, { fusion: 'weighted', recencyHalfLifeDays: 90, now: NOW, ...opts });

    it('puts the fact from the period first and does not decay it', () => {
        expect(rank({}).map((h) => h.id)).toEqual(['a-new', 'b-old']);
        const [first, second] = rank({ timeAware: true });
        expect(first!.id).toBe('b-old');
        expect(first!.score).toBeCloseTo(second!.score * 1.25);
    });

    it('is a boost, not a filter, and changes nothing without a period', () => {
        expect(rank({ timeAware: true })).toHaveLength(2);
        const plain = (opts: object) => hybridRetrieve({ text: 'release notes' }, facts, { recencyHalfLifeDays: 90, now: NOW, ...opts });
        expect(plain({ timeAware: true })).toEqual(plain({}));
    });
});
