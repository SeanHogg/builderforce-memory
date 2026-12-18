/**
 * eval/recallMetrics.ts — the pure per-case metrics of the recall benchmark.
 *
 * Every function reads the ranked hit ids and the case's graded labels
 * (`docId -> 1..3`), and applies `k` itself so it is correct standalone. Ranks are
 * POSITIONS in the returned list: a doc id repeated in the hits keeps its slot but
 * earns nothing there (grade 0), so a system cannot inflate its score by returning
 * the same source twice, and the duplicate still pushes later hits down. Recall and
 * precision count the distinct ids in the top k.
 *
 * nDCG is the package's ONE graded nDCG (`ndcgAtK` from `stats/scores`), fed so that
 * its ideal ranking is built from EVERY labeled relevant doc — not just the ones
 * retrieved.
 */

import { ndcgAtK } from '../stats/scores.js';
import type { RecallCorpusDoc, RecallHit, RecallScopeRef } from './recallTypes.js';

type Labels = Readonly<Record<string, number>>;

const gradeOf = (relevant: Labels, id: string): number =>
    Object.prototype.hasOwnProperty.call(relevant, id) ? (relevant[id] ?? 0) : 0;

/** Per position of the top `k`: the doc's grade at its first occurrence, 0 for a repeat. */
function positionalGrades(hitIds: readonly string[], relevant: Labels, k: number): number[] {
    const seen = new Set<string>();
    return hitIds.slice(0, Math.max(0, k)).map((id) => {
        if (seen.has(id)) return 0;
        seen.add(id);
        return gradeOf(relevant, id);
    });
}

/** Distinct relevant ids among the top `k`. */
const relevantFound = (hitIds: readonly string[], relevant: Labels, k: number): number =>
    new Set(hitIds.slice(0, Math.max(0, k)).filter((id) => gradeOf(relevant, id) > 0)).size;

const relevantCount = (relevant: Labels): number => Object.values(relevant).filter((g) => g > 0).length;

/** Fraction of the labeled relevant docs found in the top k. 0 when nothing is labeled relevant. */
export function recallAtK(hitIds: readonly string[], relevant: Labels, k: number): number {
    const total = relevantCount(relevant);
    return total === 0 ? 0 : relevantFound(hitIds, relevant, k) / total;
}

/** Distinct relevant hits in the top k, divided by k (the standard P@k: a short list is not rewarded). */
export function precisionAtK(hitIds: readonly string[], relevant: Labels, k: number): number {
    return k <= 0 ? 0 : relevantFound(hitIds, relevant, k) / k;
}

/** 1 / position of the first relevant hit within the top k (repeats keep their slot), else 0. */
export function reciprocalRank(hitIds: readonly string[], relevant: Labels, k: number): number {
    const at = positionalGrades(hitIds, relevant, k).findIndex((g) => g > 0);
    return at < 0 ? 0 : 1 / (at + 1);
}

/**
 * Graded nDCG@k. The shared `stats` nDCG takes DCG from the first k entries and the
 * ideal from all entries sorted, so it is handed the top-k positional grades padded
 * to k, followed by the grades of the relevant docs that were NOT retrieved: those
 * never add to DCG, but they do raise the ideal — missing a grade-3 doc costs nDCG.
 */
export function gradedNdcgAtK(hitIds: readonly string[], relevant: Labels, k: number): number {
    if (k <= 0) return 0;
    const top = hitIds.slice(0, k);
    const gains = positionalGrades(hitIds, relevant, k);
    while (gains.length < k) gains.push(0);
    const retrieved = new Set(top);
    for (const [id, grade] of Object.entries(relevant)) {
        if (grade > 0 && !retrieved.has(id)) gains.push(grade);
    }
    return ndcgAtK(gains, k);
}

/** True when `scope` is one of `allowed` (exact kind + id). */
export function isScopeAllowed(scope: RecallScopeRef, allowed: readonly RecallScopeRef[]): boolean {
    return allowed.some((a) => a.kind === scope.kind && a.id === scope.id);
}

/**
 * The hit ids the caller may NOT read: a doc whose scope is outside `allowed`, and any
 * id that is not in the corpus at all — an unknown source is an unauthorized source.
 * In hit order, each id once. Pass the FULL list a system returned, not a top-k slice:
 * a leak ranked below k still reached the caller.
 */
export function scopeLeaks(
    hits: readonly RecallHit[],
    corpusById: ReadonlyMap<string, RecallCorpusDoc>,
    allowed: readonly RecallScopeRef[],
): string[] {
    const out: string[] = [];
    const seen = new Set<string>();
    for (const hit of hits) {
        if (seen.has(hit.id)) continue;
        seen.add(hit.id);
        const doc = corpusById.get(hit.id);
        if (!doc || !isScopeAllowed(doc.scope, allowed)) out.push(hit.id);
    }
    return out;
}
