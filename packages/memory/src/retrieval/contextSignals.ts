/**
 * contextSignals.ts — what a fact's surroundings say about it: the facts written just before and
 * after it, and who said it. Both are opt-in ranking signals of the hybrid pipeline
 * (`contextWeight` and `speakerBoost`).
 *
 * In a conversation, the reply that answers a question often leaves the subject out ("Yes, in
 * May!"), so no keyword finds it, while the message it replies to matches well. Only facts that
 * open with a speaker ("Ann: …") are linked: notes saved one after another need not be related.
 *
 * Pure and zero-dependency.
 */

import type { RankedArm, RetrievalCandidate } from './hybridTypes.js';
import { compareHits } from './order.js';

/** Facts written further apart than this are not part of the same exchange. */
const MAX_GAP_MS = 30 * 60_000;

/** "Ann: …" at the start of a fact. */
const SPEAKER_PREFIX = /^(\p{Lu}[\p{L}\p{M}]{1,39}):\s/u;

/** Labels that open a note the way a name opens a turn ("Decision: use pnpm"). English only. */
const NOTE_LABELS: ReadonlySet<string> = new Set([
    'action', 'bug', 'context', 'convention', 'decision', 'example', 'fact', 'fix', 'fixme', 'goal', 'idea',
    'important', 'issue', 'lesson', 'note', 'notes', 'plan', 'preference', 'problem', 'project', 'reason',
    'reminder', 'result', 'rule', 'solution', 'status', 'summary', 'task', 'tip', 'todo', 'update', 'warning',
]);

/**
 * Per conversation turn (a fact that opens with a speaker), the turns written directly before and
 * after it, at most {@link MAX_GAP_MS} away. Order is `timestamp`, then `seq`, then input order.
 * Any other fact, and a turn with no timestamp, has no neighbours.
 */
export function adjacentFacts(candidates: readonly RetrievalCandidate[]): Map<string, string[]> {
    const ordered = candidates
        .filter((c): c is RetrievalCandidate & { timestamp: number } => Number.isFinite(c.timestamp) && speakerOf(c.text) !== undefined)
        .sort((a, b) => a.timestamp - b.timestamp || (a.seq ?? 0) - (b.seq ?? 0));
    const adjacent = new Map<string, string[]>();
    const link = (from: string, to: string): void => {
        const linked = adjacent.get(from);
        if (linked) linked.push(to);
        else adjacent.set(from, [to]);
    };
    for (let i = 1; i < ordered.length; i++) {
        const before = ordered[i - 1]!, after = ordered[i]!;
        if (after.timestamp - before.timestamp > MAX_GAP_MS) continue;
        link(before.id, after.id);
        link(after.id, before.id);
    }
    return adjacent;
}

/**
 * `arm` with each fact's score raised by `weight` × its best neighbour's ORIGINAL score, so a
 * boost cannot travel further than one step. A neighbour of a hit joins the arm even when it
 * did not match by itself.
 */
export function withNeighbours(
    arm: readonly RankedArm[],
    adjacent: ReadonlyMap<string, readonly string[]>,
    weight: number,
): RankedArm[] {
    const own = new Map(arm.map(({ id, score }) => [id, Math.max(0, score)]));
    const ids = new Set(own.keys());
    for (const id of own.keys()) for (const neighbour of adjacent.get(id) ?? []) ids.add(neighbour);
    const boosted: RankedArm[] = [];
    for (const id of ids) {
        let best = 0;
        for (const neighbour of adjacent.get(id) ?? []) best = Math.max(best, own.get(neighbour) ?? 0);
        const score = (own.get(id) ?? 0) + weight * best;
        if (score > 0) boosted.push({ id, score });
    }
    return boosted.sort(compareHits);
}

/** The lowercased name a fact opens with ("Ann: I moved" → "ann"), when it has one. A note label is not a name. */
export function speakerOf(text: string): string | undefined {
    const name = SPEAKER_PREFIX.exec(text)?.[1]!.toLowerCase();
    return name !== undefined && NOTE_LABELS.has(name) ? undefined : name;
}

/** The lowercased words of a query, to look a {@link speakerOf} name up in. */
export function queryWords(query: string): ReadonlySet<string> {
    return new Set(query.toLowerCase().match(/[\p{L}\p{M}]+/gu) ?? []);
}
