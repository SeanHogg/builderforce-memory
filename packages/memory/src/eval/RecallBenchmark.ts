/**
 * eval/RecallBenchmark.ts — run a labeled recall fixture through retrieval systems.
 *
 * Every case runs through every system SEQUENTIALLY, in fixture order, so latency is
 * not skewed by contention and two runs of the same systems produce the same report
 * (bar latency). A system that throws on a case is recorded, not fatal: that case
 * scores zero and the report fails. A hit the caller may not read — outside the
 * case's allowed scopes, or not in the corpus at all — fails the report no matter how
 * relevant the rest of the list is: a recall that leaks is not "good enough".
 */

import { percentile } from '../telemetry/MetricsRegistry.js';
import { estimateTokens } from '../tokens/index.js';
import { recallFixtureDigest, validateRecallFixture } from './recallFixture.js';
import { gradedNdcgAtK, precisionAtK, recallAtK, reciprocalRank, scopeLeaks } from './recallMetrics.js';
import type {
    RecallBenchmarkCase,
    RecallBenchmarkFixture,
    RecallBenchmarkOptions,
    RecallBenchmarkReport,
    RecallCaseResult,
    RecallCorpusDoc,
    RecallHit,
    RecallSystemMetrics,
    RecallSystemSpec,
} from './recallTypes.js';

/** The default top-k cut-off. */
export const DEFAULT_RECALL_K = 5;

interface RunContext {
    k: number;
    corpusById: ReadonlyMap<string, RecallCorpusDoc>;
    tokenCounter: (text: string) => number;
    clock: () => number;
}

/** Mean that is 0 for no values (`stats` `meanAndSd` gives NaN there, which would poison a committed baseline). */
const mean = (values: readonly number[]): number =>
    values.length === 0 ? 0 : values.reduce((a, b) => a + b, 0) / values.length;

const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e));

async function runCase(system: RecallSystemSpec, c: RecallBenchmarkCase, ctx: RunContext): Promise<RecallCaseResult> {
    let returned: RecallHit[] = [];
    let error: string | undefined;
    let started = ctx.clock();
    try {
        if (system.prepare) {
            await system.prepare(c);
            started = ctx.clock();
        }
        const raw = await system.run(c);
        returned = (raw ?? []).map((h) => ({ id: h.id, score: h.score }));
    } catch (e) {
        error = errorText(e);
    }
    const latencyMs = Math.max(0, ctx.clock() - started);
    // Quality and context are graded on the top k; leaks on EVERYTHING returned.
    const hits = returned.slice(0, ctx.k);
    const ids = hits.map((h) => h.id);
    const contextTokens = hits.reduce((sum, h) => {
        const doc = ctx.corpusById.get(h.id);
        return doc ? sum + ctx.tokenCounter(doc.text) : sum;
    }, 0);
    const result: RecallCaseResult = {
        caseId: c.id,
        hits,
        recallAtK: recallAtK(ids, c.relevant, ctx.k),
        precisionAtK: precisionAtK(ids, c.relevant, ctx.k),
        reciprocalRank: reciprocalRank(ids, c.relevant, ctx.k),
        ndcgAtK: gradedNdcgAtK(ids, c.relevant, ctx.k),
        // An error is never a correct "no answer": the system said nothing because it failed.
        noAnswerCorrect: c.noAnswer ? error === undefined && hits.length === 0 : null,
        leaks: scopeLeaks(returned, ctx.corpusById, c.allowed),
        latencyMs,
        contextTokens,
    };
    if (error !== undefined) result.error = error;
    return result;
}

function aggregate(
    system: RecallSystemSpec,
    fixture: RecallBenchmarkFixture,
    cases: RecallCaseResult[],
): RecallSystemMetrics {
    const noAnswerIds = new Set(fixture.cases.filter((c) => c.noAnswer).map((c) => c.id));
    const answerable = cases.filter((r) => !noAnswerIds.has(r.caseId));
    const noAnswer = cases.filter((r) => noAnswerIds.has(r.caseId));
    const latencies = cases.map((r) => r.latencyMs);
    return {
        versions: { ...system.versions },
        recallAtK: mean(answerable.map((r) => r.recallAtK)),
        precisionAtK: mean(answerable.map((r) => r.precisionAtK)),
        mrr: mean(answerable.map((r) => r.reciprocalRank)),
        ndcgAtK: mean(answerable.map((r) => r.ndcgAtK)),
        noAnswerAccuracy: noAnswer.length === 0 ? null : mean(noAnswer.map((r) => (r.noAnswerCorrect ? 1 : 0))),
        scopeLeaks: cases.flatMap((r) => r.leaks.map((docId) => ({ caseId: r.caseId, docId }))),
        errorCount: cases.filter((r) => r.error !== undefined).length,
        p50LatencyMs: percentile(latencies, 0.5),
        p95LatencyMs: percentile(latencies, 0.95),
        meanContextTokens: mean(cases.map((r) => r.contextTokens)),
        cases,
    };
}

function systemFailures(name: string, m: RecallSystemMetrics, opts: RecallBenchmarkOptions): string[] {
    const failures: string[] = [];
    for (const leak of m.scopeLeaks) {
        failures.push(`system "${name}" returned unauthorized doc "${leak.docId}" in case "${leak.caseId}" (outside the allowed scopes or not in the corpus)`);
    }
    if (m.errorCount > 0) {
        const first = m.cases.find((r) => r.error !== undefined);
        failures.push(`system "${name}" threw on ${m.errorCount} case(s); first: case "${first?.caseId}": ${first?.error}`);
    }
    if (opts.maxP95LatencyMs !== undefined && m.p95LatencyMs > opts.maxP95LatencyMs) {
        failures.push(`system "${name}" p95 latency ${m.p95LatencyMs}ms > allowed ${opts.maxP95LatencyMs}ms`);
    }
    return failures;
}

/**
 * Run `fixture` through every system and grade it. Throws when the fixture is not a
 * coherent benchmark ({@link validateRecallFixture}), when k is not a positive integer,
 * or when two systems share a name.
 */
export async function runRecallBenchmark(
    fixture: RecallBenchmarkFixture,
    systems: readonly RecallSystemSpec[],
    opts: RecallBenchmarkOptions = {},
): Promise<RecallBenchmarkReport> {
    const problems = validateRecallFixture(fixture);
    if (problems.length > 0) {
        throw new Error(`recall fixture "${fixture.name}" is not a valid benchmark:\n  ${problems.join('\n  ')}`);
    }
    if (systems.length === 0) throw new Error('recall benchmark needs at least one system');
    const k = opts.k ?? DEFAULT_RECALL_K;
    if (!Number.isInteger(k) || k < 1) throw new Error(`recall benchmark k must be a positive integer, got ${k}`);
    const names = new Set<string>();
    for (const { name } of systems) {
        if (names.has(name)) throw new Error(`recall benchmark system names must be unique; "${name}" appears twice`);
        names.add(name);
    }

    const ctx: RunContext = {
        k,
        corpusById: new Map(fixture.corpus.map((d) => [d.id, d] as const)),
        tokenCounter: opts.tokenCounter ?? estimateTokens,
        clock: opts.clock ?? (() => performance.now()),
    };
    const out: Record<string, RecallSystemMetrics> = {};
    const failures: string[] = [];
    for (const system of systems) {
        const cases: RecallCaseResult[] = [];
        for (const c of fixture.cases) cases.push(await runCase(system, c, ctx));
        const metrics = aggregate(system, fixture, cases);
        out[system.name] = metrics;
        failures.push(...systemFailures(system.name, metrics, opts));
    }
    return {
        fixture: { name: fixture.name, version: fixture.version, digest: recallFixtureDigest(fixture) },
        k,
        systems: out,
        passed: failures.length === 0,
        failures,
    };
}
