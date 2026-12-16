/**
 * knowledge/reviewAnalyse.ts — the `analyse` stage of a review: every pack's analyzers run in parallel, under their own progress
 * row, and their output goes to the extract cache (perception, never memory). Moved out of review.ts.
 *
 * A failing analyzer never aborts the review — its output is simply not stored (the file-level facts are already durable), so
 * one bad pack cannot sink the run — but it is never silent either: it is recorded in `report.failures` (`kind: 'analyzer'`, phase `analyse`, path
 * `analyzer:<pack id>`) and the other analyzers keep running.
 */

import type { AnalyzerProgress, Extracted } from './model.js';
import type { ReviewContext } from './reviewContext.js';
import { reasonOf } from './reviewRunModel.js';
import { analysisIdentity, analysisReusable } from './analysisReuse.js';
import { cooperativeBudget, type CooperativeBudget } from './cooperative.js';

/** The `path` an analyzer failure is recorded under. */
export const analyzerFailurePath = (packId: string): string => `analyzer:${packId}`;
/** The `path` of the one step a reused analysis records (outcome `cached`, reason `reused`). */
const analyzerReusedPath = 'analyzer:*';

/**
 * Runs the analyzers and stores what they extracted. Each pack's latest count is summed; only `done` is monotonic. The caller
 * opened the `analyse` row (as 0/1); this closes it.
 */
export async function runAnalyzers(c: ReviewContext): Promise<void> {
    const { packs, signal } = c.args;
    // An unchanged tree under an unchanged identity (analysisReuse.ts): no analyzer runs, no extract is written, the row closes at once.
    const identity = analysisIdentity(c);
    if (await analysisReusable(c, identity)) {
        c.report.analysisReused = true;
        c.analysisStamp = identity!;
        c.args.onStep?.({ path: analyzerReusedPath, phase: 'analyse', ms: 0, outcome: 'cached', reason: 'reused' });
        c.progress({ phase: 'analyse', done: 1, total: 1 });
        return;
    }
    const latest = new Map<number, AnalyzerProgress>();
    const sum = () => {
        let done = 0; let total = 0;
        for (const v of latest.values()) { done += v.done; total += v.total; }
        return { done, total: Math.max(1, total) };
    };
    const analysed = await Promise.all(
        packs.filter((p) => p.analyzers).map(async (p, k): Promise<Extracted[]> => {
            let settled = false;
            // A total may grow as a pack discovers more work. A callback after its pack settled is dropped.
            const onProgress = (a: AnalyzerProgress) => {
                if (settled) return;
                latest.set(k, { done: a.done, total: a.total });
                c.progress({ phase: 'analyse', ...sum(), ...(a.path !== undefined ? { path: a.path } : {}) });
            };
            try {
                return await p.analyzers!.analyse(c.rootId, signal, onProgress);
            } catch (error) {
                // Never silent, never zero-findings: the run records the failure AND flags the pack's analysis as not
                // measured, so the compare marks its findings `not_comparable` (`analyzer-failed:<id>`) instead of
                // presenting a missing run as a fix (PRD 41 §8 Part B, §C9).
                const reason = reasonOf(error);
                c.report.failures.push({ kind: 'analyzer', path: analyzerFailurePath(p.id), phase: 'analyse', reason });
                (c.report.analyzerStatus ??= []).push({ id: p.id, status: 'failed', reason });
                return [];
            } finally { settled = true; }
        }),
    );
    // Close the row whatever the analyzers reported (none, short, or a throw).
    const closing = Math.max(1, sum().total);
    c.progress({ phase: 'analyse', done: closing, total: closing });
    // Stamped (once the run is durable) only when every analyzer finished: a failed one is analysed again next review.
    if (identity) c.analysisStamp = c.report.analyzerStatus?.length ? null : identity;
    return storeAnalysed(c, analysed);
}

/**
 * Writes only the outputs the store does not hold: an extract is named by its content hash, so a row already there is the same row.
 * The check is by KEY (`hasExtracted`: no body loaded, none retained); a store without it is simply written to. A held row that is
 * only the source's previous body (a revert A→B→A) is made current again, never left behind the newer one.
 *
 * Cooperative: a store that resolves in microtasks would make the whole loop one macrotask (thousands of outputs on a host's
 * UI thread), so it hands the event loop back whenever `budget` is due, and stops after a pause once `c.args.signal` is aborted
 * (the run is then marked aborted by its caller, so no analysis stamp is saved over the outputs left unstored).
 */
export async function storeAnalysed(
    c: ReviewContext, analysed: readonly Extracted[][], budget: CooperativeBudget = cooperativeBudget(),
): Promise<void> {
    const { store, signal } = c.args;
    for (const packResults of analysed) {
        for (const ex of packResults) {
            if (budget.due()) {
                await budget.pause();
                if (signal?.aborted) return;
            }
            const standing = await store.hasExtracted?.(ex.sourceHash, ex.sourceRef);
            if (standing === 'current') continue;
            if (standing === 'held' && store.markExtractedCurrent) {
                await store.markExtractedCurrent(ex.sourceHash, ex.sourceRef);
                continue;
            }
            await store.putExtracted?.(ex.sourceHash, [ex]);
            c.report.extracted += 1;
        }
    }
}
