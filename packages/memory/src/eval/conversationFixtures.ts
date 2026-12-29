/**
 * eval/conversationFixtures.ts — the public conversation-memory datasets as recall fixtures.
 *
 * LongMemEval and LoCoMo label which session or turn holds each answer, which is what
 * the recall benchmark grades. The scores are RETRIEVAL scores: they are not comparable
 * with published figures that grade a model's answers.
 */

import { monthIndex } from '../retrieval/timeWindow.js';
import type { RecallBenchmarkCase, RecallBenchmarkFixture, RecallCorpusDoc, RecallScopeRef } from './recallTypes.js';

/** One LongMemEval question with its own haystack of sessions. */
export interface LongMemEvalRow {
    question_id: string;
    question_type: string;
    question: string;
    answer: string | number;
    question_date: string;
    haystack_dates: string[];
    haystack_session_ids: string[];
    haystack_sessions: Array<Array<{ role: string; content: string }>>;
    answer_session_ids: string[];
}

export interface LoCoMoTurn { speaker: string; dia_id: string; text: string; blip_caption?: string }

/** One LoCoMo conversation. `conversation` also holds `session_N` and `session_N_date_time`. */
export interface LoCoMoSample {
    sample_id: string;
    conversation: Record<string, unknown>;
    qa: Array<{ question: string; answer?: string | number; evidence?: string[]; category: number }>;
}

export interface ConversationFixtureOptions {
    /** Keep questions with no labeled document, for grading answers instead of retrieval. */
    allQuestions?: boolean;
}

export interface ConversationFixture {
    fixture: RecallBenchmarkFixture;
    /** Questions left out because nothing in the corpus is labeled as their answer; 0 with `allQuestions`. */
    skipped: number;
    /** Dates that could not be read; those documents and questions carry no time. */
    undated: number;
}

const FIXTURE_VERSION = '1';
const REVISION = '1';
const RELEVANT_GRADE = 1;
/** LongMemEval's marker for questions whose answer is deliberately absent. Its authors skip them for retrieval too. */
const ABSTENTION_SUFFIX = '_abs';

/** "2023/05/30 (Tue) 23:40", as UTC. */
function longMemEvalDate(text: string): number | undefined {
    const m = /^(\d{4})\/(\d{2})\/(\d{2})\D+(\d{1,2}):(\d{2})/.exec(text ?? '');
    return m ? Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]), Number(m[5])) : undefined;
}

/** "1:56 pm on 8 May, 2023", as UTC. */
function loCoMoDate(text: unknown): number | undefined {
    const m = /^(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([a-z]+),?\s+(\d{4})/i.exec(String(text ?? ''));
    const month = m ? monthIndex(m[5]!) : -1;
    if (!m || month < 0) return undefined;
    const hour = (Number(m[1]) % 12) + (m[3]!.toLowerCase() === 'pm' ? 12 : 0);
    return Date.UTC(Number(m[6]), month, Number(m[4]), hour, Number(m[2]));
}

const timeMetadata = (timestamp: number | undefined): Pick<RecallCorpusDoc, 'metadata'> =>
    timestamp === undefined ? {} : { metadata: { timestamp } };

/** Collects a fixture; a question with no labeled document in the corpus is counted, and added only with `allQuestions`. */
class FixtureBuilder {
    private readonly corpus = new Map<string, RecallCorpusDoc>();
    private readonly cases: RecallBenchmarkCase[] = [];
    private skipped = 0;
    private undated = 0;

    constructor(private readonly options: ConversationFixtureOptions) {}

    /** `timestamp`, counting it when the date could not be read. */
    dated(timestamp: number | undefined): number | undefined {
        if (timestamp === undefined) this.undated++;
        return timestamp;
    }

    addDoc(doc: RecallCorpusDoc): void {
        // A session listed twice in one haystack is one document.
        if (!this.corpus.has(doc.id)) this.corpus.set(doc.id, doc);
    }

    addCase(c: Omit<RecallBenchmarkCase, 'relevant' | 'allowed'>, scope: RecallScopeRef, evidence: readonly string[]): void {
        const known = evidence.filter((id) => this.corpus.has(id));
        const labeled = known.length > 0;
        if (!labeled && !this.options.allQuestions) {
            this.skipped++;
            return;
        }
        this.cases.push({
            ...c,
            allowed: [scope],
            relevant: Object.fromEntries(known.map((id) => [id, RELEVANT_GRADE])),
            ...(labeled ? {} : { noAnswer: true }),
        });
    }

    build(name: string): ConversationFixture {
        const fixture = { name, version: FIXTURE_VERSION, corpus: [...this.corpus.values()], cases: this.cases };
        return { fixture, skipped: this.skipped, undated: this.undated };
    }
}

/** LongMemEval: one document per session, one scope per question. */
export function fromLongMemEval(rows: readonly LongMemEvalRow[], options: ConversationFixtureOptions = {}): ConversationFixture {
    const builder = new FixtureBuilder(options);
    for (const row of rows) {
        const scope = { kind: 'question', id: row.question_id };
        const docId = (session: string): string => `${row.question_id}/${session}`;
        const leftOut = !options.allQuestions && row.question_id.endsWith(ABSTENTION_SUFFIX);
        if (!leftOut) {
            row.haystack_sessions.forEach((turns, i) => {
                const session = row.haystack_session_ids[i]!;
                builder.addDoc({
                    id: docId(session),
                    text: turns.map((turn) => `${turn.role}: ${turn.content}`).join('\n'),
                    sourceId: session,
                    revision: REVISION,
                    scope,
                    ...timeMetadata(builder.dated(longMemEvalDate(row.haystack_dates[i]!))),
                });
            });
        }
        const askedAt = leftOut ? undefined : builder.dated(longMemEvalDate(row.question_date));
        builder.addCase({
            id: row.question_id,
            query: row.question,
            tags: [row.question_type],
            ...(askedAt === undefined ? {} : { askedAt }),
        }, scope, row.answer_session_ids.map(docId));
    }
    return builder.build('longmemeval');
}

/** LoCoMo: one document per turn, one scope per conversation. Questions are asked at its last dated session. */
export function fromLoCoMo(samples: readonly LoCoMoSample[], options: ConversationFixtureOptions = {}): ConversationFixture {
    const builder = new FixtureBuilder(options);
    for (const { sample_id, conversation, qa } of samples) {
        const scope = { kind: 'conversation', id: sample_id };
        const docId = (dia: string): string => `${sample_id}/${dia}`;
        let askedAt: number | undefined;
        for (const [session, turns] of Object.entries(conversation)) {
            if (!/^session_\d+$/.test(session) || !Array.isArray(turns)) continue;
            const timestamp = builder.dated(loCoMoDate(conversation[`${session}_date_time`]));
            if (timestamp !== undefined) askedAt = Math.max(askedAt ?? timestamp, timestamp);
            for (const turn of turns as LoCoMoTurn[]) {
                builder.addDoc({
                    id: docId(turn.dia_id),
                    text: `${turn.speaker}: ${turn.text}${turn.blip_caption ? ` [image: ${turn.blip_caption}]` : ''}`,
                    sourceId: `${sample_id}/${session}`,
                    revision: REVISION,
                    scope,
                    ...timeMetadata(timestamp),
                });
            }
        }
        qa.forEach((item, i) => builder.addCase({
            id: `${sample_id}/q${i}`,
            query: item.question,
            tags: [`category-${item.category}`],
            ...(askedAt === undefined ? {} : { askedAt }),
        }, scope, (item.evidence ?? []).flatMap((ids) => ids.split(/[;,\s]+/)).map(docId)));
    }
    return builder.build('locomo');
}
