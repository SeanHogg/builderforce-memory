/**
 * eval/recallBaseline.ts — the committed recall baseline and the regression verdict.
 *
 * {@link toRecallBaseline} strips a report to what is stable across machines — the
 * quality aggregates and context size, rounded to 4 decimals — so the JSON a repo
 * commits only changes when recall does. Latency is machine-dependent and never part
 * of it. {@link compareRecallBaseline} refuses to compare different evals (fixture
 * digest, version or k differ), never passes a report that itself failed (a leak or a
 * system error), fails on a quality drop beyond `maxDrop` or a context growth beyond
 * `maxContextGrowth`, and lists gains so a needed baseline refresh is visible rather
 * than silently absorbed. Current values are rounded exactly as the baseline was, so
 * a report always passes against its own baseline, even at zero tolerance.
 */

import { roundTo } from '../knowledge/refs.js';
import { BASELINE_RATIO_EPSILON } from './baseline.js';
import type {
    RecallBaseline,
    RecallBaselineSystem,
    RecallBaselineTolerance,
    RecallBaselineVerdict,
    RecallBenchmarkReport,
    RecallSystemMetrics,
} from './recallTypes.js';

/** Default max absolute drop of a quality metric. */
export const DEFAULT_RECALL_MAX_DROP = 0.02;
/** Default max relative growth of `meanContextTokens`. */
export const DEFAULT_RECALL_MAX_CONTEXT_GROWTH = 0.10;

/** Decimals a committed baseline keeps. */
const BASELINE_PLACES = 4;
const QUALITY_METRICS = ['recallAtK', 'precisionAtK', 'mrr', 'ndcgAtK'] as const;

const r4 = (n: number): number => roundTo(n, BASELINE_PLACES);
/** A fraction as a percentage without float noise (0.1 → "10%", 0.075 → "7.5%"). */
const pct = (fraction: number): string => `${roundTo(fraction * 100, 2)}%`;

type Collect = Omit<RecallBaselineVerdict, 'passed'>;

/** The committed form of a report: per-system aggregates only, rounded to 4 decimals, no latency. */
export function toRecallBaseline(report: RecallBenchmarkReport): RecallBaseline {
    const systems: Record<string, RecallBaselineSystem> = {};
    for (const name of Object.keys(report.systems).sort()) {
        const m = report.systems[name]!;
        systems[name] = {
            versions: { ...m.versions },
            recallAtK: r4(m.recallAtK),
            precisionAtK: r4(m.precisionAtK),
            mrr: r4(m.mrr),
            ndcgAtK: r4(m.ndcgAtK),
            noAnswerAccuracy: m.noAnswerAccuracy === null ? null : r4(m.noAnswerAccuracy),
            meanContextTokens: r4(m.meanContextTokens),
        };
    }
    return { fixture: { ...report.fixture }, k: report.k, systems };
}

function differentEval(report: RecallBenchmarkReport, baseline: RecallBaseline): string[] {
    const out: string[] = [];
    if (report.fixture.digest !== baseline.fixture.digest) {
        out.push(`different eval: fixture digest ${report.fixture.digest} ≠ baseline ${baseline.fixture.digest}`);
    }
    if (report.fixture.version !== baseline.fixture.version) {
        out.push(`different eval: fixture version "${report.fixture.version}" ≠ baseline "${baseline.fixture.version}"`);
    }
    if (report.k !== baseline.k) out.push(`different eval: k=${report.k} ≠ baseline k=${baseline.k}`);
    return out;
}

function compareMetric(system: string, metric: string, current: number, base: number, maxDrop: number, out: Collect): void {
    const cur = r4(current);
    const delta = cur - base;
    if (-delta > maxDrop + BASELINE_RATIO_EPSILON) {
        out.regressions.push(`system "${system}" ${metric} dropped ${base} → ${cur} (max drop ${maxDrop})`);
    } else if (delta > maxDrop + BASELINE_RATIO_EPSILON) {
        out.improvements.push(`system "${system}" ${metric} rose ${base} → ${cur}`);
    }
}

function compareContext(system: string, current: number, base: number, maxGrowth: number, out: Collect): void {
    const cur = r4(current);
    if (cur > base * (1 + maxGrowth) + BASELINE_RATIO_EPSILON) {
        out.regressions.push(`system "${system}" meanContextTokens grew ${base} → ${cur} (max growth ${pct(maxGrowth)})`);
    } else if (cur < base * (1 - maxGrowth) - BASELINE_RATIO_EPSILON) {
        out.improvements.push(`system "${system}" meanContextTokens shrank ${base} → ${cur}`);
    }
}

function versionNotes(system: string, current: Record<string, string>, base: Record<string, string>): string[] {
    const keys = [...new Set([...Object.keys(base), ...Object.keys(current)])].sort();
    return keys
        .filter((key) => current[key] !== base[key])
        .map((key) => `system "${system}" ${key} version changed: ${base[key] ?? '(none)'} → ${current[key] ?? '(none)'}`);
}

function compareSystem(name: string, m: RecallSystemMetrics | undefined, base: RecallBaselineSystem, tol: Required<RecallBaselineTolerance>, out: Collect): void {
    if (!m) {
        out.regressions.push(`system "${name}" is in the baseline but missing from the report`);
        return;
    }
    out.notes.push(...versionNotes(name, m.versions, base.versions));
    for (const metric of QUALITY_METRICS) compareMetric(name, metric, m[metric], base[metric], tol.maxDrop, out);
    if (base.noAnswerAccuracy !== null && m.noAnswerAccuracy !== null) {
        compareMetric(name, 'noAnswerAccuracy', m.noAnswerAccuracy, base.noAnswerAccuracy, tol.maxDrop, out);
    } else if (base.noAnswerAccuracy !== m.noAnswerAccuracy) {
        out.regressions.push(`system "${name}" noAnswerAccuracy is ${m.noAnswerAccuracy} but the baseline has ${base.noAnswerAccuracy}`);
    }
    compareContext(name, m.meanContextTokens, base.meanContextTokens, tol.maxContextGrowth, out);
}

/**
 * Compare a fresh report to a committed baseline. Fails on a different eval, a report
 * that failed on its own (its failures are carried into the regressions), a baseline
 * system missing from the report, a quality metric (recall, precision, MRR, nDCG,
 * no-answer accuracy) dropping more than `maxDrop`, or mean context tokens growing
 * more than `maxContextGrowth`. Latency is not compared; changed system versions are
 * `notes`, never regressions.
 */
export function compareRecallBaseline(
    report: RecallBenchmarkReport,
    baseline: RecallBaseline,
    tolerance: RecallBaselineTolerance = {},
): RecallBaselineVerdict {
    const tol: Required<RecallBaselineTolerance> = {
        maxDrop: tolerance.maxDrop ?? DEFAULT_RECALL_MAX_DROP,
        maxContextGrowth: tolerance.maxContextGrowth ?? DEFAULT_RECALL_MAX_CONTEXT_GROWTH,
    };
    const mismatch = differentEval(report, baseline);
    const ownFailures = report.passed ? [] : report.failures.length > 0 ? [...report.failures] : ['the report did not pass'];
    if (mismatch.length > 0) return { passed: false, regressions: [...mismatch, ...ownFailures], improvements: [], notes: [] };

    const out: Collect = { regressions: ownFailures, improvements: [], notes: [] };
    for (const name of Object.keys(baseline.systems).sort()) {
        compareSystem(name, report.systems[name], baseline.systems[name]!, tol, out);
    }
    for (const name of Object.keys(report.systems).sort()) {
        if (!(name in baseline.systems)) out.improvements.push(`system "${name}" is new (not in the baseline)`);
    }
    return { passed: out.regressions.length === 0, ...out };
}
