/**
 * retrieval/timeWindow.ts — the period a recall question asks about ("last week",
 * "in March 2024", "since 2023-05-01").
 *
 * English only. Days, weeks (from Monday), months and years are UTC. A number alone is
 * never read as a year, so "error 2023" has no window. Pure given `now`.
 */

/** A half-open period `[from, to)` in Unix ms. An open end is ±Infinity. */
export interface TimeWindow { from: number; to: number }

const DAY_MS = 86_400_000;

const MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'];
const MONTH_NAME = '(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)';
const NUMBER_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];
const COUNT = `(\\d{1,3}|an?|${NUMBER_WORDS.slice(1).join('|')})`;
const YEAR = '((?:19|20)\\d{2})';

type Unit = 'day' | 'week' | 'month' | 'year';

/** Zero-based month of an English month name or abbreviation; -1 when it is not one. */
export function monthIndex(name: string): number {
    return MONTHS.indexOf(name.slice(0, 3).toLowerCase());
}

/** The calendar unit `offset` units from the one containing `now`. */
function calendarUnit(unit: Unit, offset: number, now: number): TimeWindow {
    const date = new Date(now);
    const [y, m, d] = [date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()];
    const sinceMonday = (date.getUTCDay() + 6) % 7;
    const start: Record<Unit, (n: number) => number> = {
        day  : (n) => Date.UTC(y, m, d + n),
        week : (n) => Date.UTC(y, m, d - sinceMonday + 7 * n),
        month: (n) => Date.UTC(y, m + n, 1),
        year : (n) => Date.UTC(y + n, 0, 1),
    };
    return { from: start[unit](offset), to: start[unit](offset + 1) };
}

/** The instant `count` units before `now`; a day past the end of the month becomes its last day. */
function unitsBefore(unit: Unit, count: number, now: number): number {
    if (unit === 'day') return now - count * DAY_MS;
    if (unit === 'week') return now - 7 * count * DAY_MS;
    const month = calendarUnit('month', -count * (unit === 'year' ? 12 : 1), now);
    return Math.min(month.from + (now - calendarUnit('month', 0, now).from), month.to - 1);
}

function countOf(text: string): number {
    const word = text.toLowerCase();
    if (word === 'a' || word === 'an') return 1;
    const named = NUMBER_WORDS.indexOf(word);
    return named >= 0 ? named : Number(word);
}

/** A calendar date, or null when it does not exist (2024-02-31). */
function dayWindow(year: number, month: number, day: number): TimeWindow | null {
    const from = Date.UTC(year, month, day);
    return new Date(from).getUTCMonth() === month && new Date(from).getUTCDate() === day ? { from, to: from + DAY_MS } : null;
}

const asUnit = (text: string): Unit => text.toLowerCase() as Unit;

interface TimeRule {
    pattern: RegExp;
    /** `args` are the pattern's groups after the optional since / after / before. */
    window: (args: string[], now: number) => TimeWindow | null;
}

/** Group 1 of every rule: an optional qualifier that opens one end of the period. */
const rule = (body: string, window: TimeRule['window'], qualifier = '(?:(since|after|before)\\s+)?'): TimeRule =>
    ({ pattern: new RegExp(`\\b${qualifier}${body}(?!\\w)`, 'i'), window });

const YEAR_CUE = '(in|during|since|after|before)\\s+';

/** First match wins, so the most specific expressions come first. */
const TIME_RULES: readonly TimeRule[] = [
    rule('(\\d{4})-(\\d{2})-(\\d{2})(?:T[\\d:.]+Z?)?', ([y, m, d]) => dayWindow(Number(y), Number(m) - 1, Number(d))),
    rule(`(${MONTH_NAME})\\.?\\s+(\\d{1,2})(?:st|nd|rd|th)?,?\\s+${YEAR}`, ([m, d, y]) => dayWindow(Number(y), monthIndex(m!), Number(d))),
    rule(`(\\d{1,2})(?:st|nd|rd|th)?\\s+(?:of\\s+)?(${MONTH_NAME})\\.?,?\\s+${YEAR}`, ([d, m, y]) => dayWindow(Number(y), monthIndex(m!), Number(d))),
    rule(`(${MONTH_NAME})\\.?,?\\s+(?:of\\s+)?${YEAR}`, ([m, y]) => calendarUnit('month', 0, Date.UTC(Number(y), monthIndex(m!), 1))),
    rule('today', (_, now) => calendarUnit('day', 0, now)),
    rule('yesterday', (_, now) => calendarUnit('day', -1, now)),
    rule('(this|last)\\s+(week|month|year)', ([which, unit], now) => calendarUnit(asUnit(unit!), which!.toLowerCase() === 'this' ? 0 : -1, now)),
    rule(`(?:the\\s+)?(?:last|past)\\s+${COUNT}\\s+(day|week|month|year)s?`, ([n, unit], now) => ({ from: unitsBefore(asUnit(unit!), countOf(n!), now), to: now + 1 })),
    rule(`${COUNT}\\s+(day|week|month|year)s?\\s+ago`, ([n, unit], now) => calendarUnit(asUnit(unit!), -countOf(n!), now)),
    // A year alone, or year-month, needs one of the cue words in front; part of a longer date is neither.
    rule(`${YEAR}-(0[1-9]|1[0-2])(?!-?\\d)`, ([y, m]) => calendarUnit('month', 0, Date.UTC(Number(y), Number(m) - 1, 1)), YEAR_CUE),
    rule(`${YEAR}(?!-\\d)`, ([y]) => calendarUnit('year', 0, Date.UTC(Number(y), 0, 1)), YEAR_CUE),
];

const QUALIFIED: Record<string, (w: TimeWindow) => TimeWindow> = {
    since : (w) => ({ from: w.from, to: Infinity }),
    after : (w) => ({ from: w.to, to: Infinity }),
    before: (w) => ({ from: -Infinity, to: w.from }),
};

/** The period `query` asks about, or null when it names none. */
export function parseTimeWindow(query: string, now: number): TimeWindow | null {
    for (const { pattern, window } of TIME_RULES) {
        const match = pattern.exec(query);
        const found = match && window(match.slice(2), now);
        if (found) return QUALIFIED[match[1]?.toLowerCase() ?? '']?.(found) ?? found;
    }
    return null;
}
