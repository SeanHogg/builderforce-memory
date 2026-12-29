/**
 * eval/recallTypes.ts — the contract of the knowledge-recall relevance benchmark (MEM-01).
 *
 * A versioned, labeled fixture (corpus + cases with graded relevance and the scopes
 * each caller may read) is run through one or more retrieval systems. The report
 * carries top-k relevance, scope leaks, latency and context tokens per system, and a
 * committed {@link RecallBaseline} turns it into a regression gate. Consumers run
 * their production recall through it, so these names are a fixed contract.
 */

/** A scope a document belongs to, or a caller may read (e.g. `{ kind: 'project', id: 'p1' }`). */
export interface RecallScopeRef { kind: string; id: string }

export interface RecallCorpusDoc {
    id: string;
    text: string;
    sourceId: string;
    revision: string;
    scope: RecallScopeRef;
    metadata?: Record<string, unknown>;
}

export interface RecallBenchmarkCase {
    id: string;
    query: string;
    /** Scopes the caller may read. A hit outside these is a LEAK. */
    allowed: RecallScopeRef[];
    /** docId -> graded relevance 1..3. Empty with noAnswer=true for no-answer cases. */
    relevant: Record<string, number>;
    noAnswer?: boolean;
    tags?: string[];
    /** When the question is asked (Unix ms), for systems that rank by time. */
    askedAt?: number;
}

export interface RecallBenchmarkFixture {
    name: string;
    version: string;
    corpus: RecallCorpusDoc[];
    cases: RecallBenchmarkCase[];
}

export interface RecallHit { id: string; score: number }

export interface RecallSystemSpec {
    name: string;
    /** e.g. { ranker: 'rankMemoryArms@v3', embedder: 'fixture-bow-v1', index: 'n/a' } — makes results attributable */
    versions: Record<string, string>;
    /** Readies the system for the case (e.g. loads its corpus). Not counted in the latency. */
    prepare?: (c: RecallBenchmarkCase) => Promise<void> | void;
    run: (c: RecallBenchmarkCase) => Promise<readonly RecallHit[]> | readonly RecallHit[];
}

export interface RecallCaseResult {
    caseId: string;
    hits: RecallHit[];
    recallAtK: number;
    precisionAtK: number;
    reciprocalRank: number;
    ndcgAtK: number;
    /** null for an answerable case; for a no-answer case, true when nothing came back. */
    noAnswerCorrect: boolean | null;
    /** Every doc id the system returned (the FULL list, not just the top k) that the caller may not read. */
    leaks: string[];
    latencyMs: number;
    contextTokens: number;
    error?: string;
}

export interface RecallSystemMetrics {
    versions: Record<string, string>;
    recallAtK: number;
    precisionAtK: number;
    mrr: number;
    ndcgAtK: number;
    /** null when the fixture has no noAnswer cases */
    noAnswerAccuracy: number | null;
    scopeLeaks: Array<{ caseId: string; docId: string }>;
    errorCount: number;
    p50LatencyMs: number;
    p95LatencyMs: number;
    /**
     * Mean context tokens per case over ALL cases (answerable, no-answer and errored),
     * counting only the top-k hits that exist in the corpus.
     */
    meanContextTokens: number;
    cases: RecallCaseResult[];
}

export interface RecallBenchmarkReport {
    fixture: { name: string; version: string; digest: string };
    k: number;
    systems: Record<string, RecallSystemMetrics>;
    passed: boolean;
    failures: string[];
}

export interface RecallBenchmarkOptions {
    /** Top-k cut-off. Default 5. */
    k?: number;
    /** Default `estimateTokens` from `../tokens`. */
    tokenCounter?: (text: string) => number;
    /** Default `performance.now`. */
    clock?: () => number;
    maxP95LatencyMs?: number;
}

/** The per-system aggregates a committed baseline keeps (no per-case detail, no latency). */
export interface RecallBaselineSystem {
    versions: Record<string, string>;
    recallAtK: number;
    precisionAtK: number;
    mrr: number;
    ndcgAtK: number;
    noAnswerAccuracy: number | null;
    meanContextTokens: number;
}

export interface RecallBaseline {
    fixture: { name: string; version: string; digest: string };
    k: number;
    systems: Record<string, RecallBaselineSystem>;
}

export interface RecallBaselineTolerance {
    /** max allowed absolute drop per quality metric, default 0.02 */
    maxDrop?: number;
    /** max allowed relative growth of meanContextTokens, default 0.10 */
    maxContextGrowth?: number;
}

export interface RecallBaselineVerdict {
    passed: boolean;
    regressions: string[];
    improvements: string[];
    /** Informational only (never a regression): e.g. a system's `versions` changed since the baseline. */
    notes: string[];
}
