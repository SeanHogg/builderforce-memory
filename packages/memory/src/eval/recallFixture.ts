/**
 * eval/recallFixture.ts — validating and fingerprinting a recall benchmark fixture.
 *
 * A fixture is only a benchmark if its labels are coherent: every labeled doc exists,
 * every relevant doc is one the caller may actually read (otherwise the perfect answer
 * would itself be a leak), and no-answer cases carry no labels. The digest is the
 * fixture's identity: two reports or a report and a baseline compare only when their
 * digests match. It is sha256 over the package's ONE canonical JSON (`knowledge/refs`
 * `canonicalJson`, keys sorted), so key order never changes it and any label does.
 */

import { canonicalJson } from '../knowledge/refs.js';
import { sha256Hex } from '../retrieval/knowledge-index/sha256.js';
import { isScopeAllowed } from './recallMetrics.js';
import type { RecallBenchmarkCase, RecallBenchmarkFixture, RecallCorpusDoc } from './recallTypes.js';

const MIN_GRADE = 1;
const MAX_GRADE = 3;

function duplicates(ids: readonly string[]): string[] {
    const seen = new Set<string>();
    const dup = new Set<string>();
    for (const id of ids) {
        if (seen.has(id)) dup.add(id);
        seen.add(id);
    }
    return [...dup];
}

function caseProblems(c: RecallBenchmarkCase, corpusById: ReadonlyMap<string, RecallCorpusDoc>): string[] {
    const problems: string[] = [];
    const labels = Object.entries(c.relevant ?? {});
    if (c.noAnswer && labels.length > 0) {
        problems.push(`case "${c.id}" is noAnswer but labels ${labels.length} relevant doc(s)`);
    }
    if (!c.noAnswer && labels.length === 0) {
        problems.push(`case "${c.id}" is answerable but labels no relevant doc (set noAnswer: true for a no-answer case)`);
    }
    for (const [docId, grade] of labels) {
        if (!Number.isInteger(grade) || grade < MIN_GRADE || grade > MAX_GRADE) {
            problems.push(`case "${c.id}" grades doc "${docId}" ${grade}; grades are integers ${MIN_GRADE}..${MAX_GRADE}`);
        }
        const doc = corpusById.get(docId);
        if (!doc) {
            problems.push(`case "${c.id}" labels doc "${docId}", which is not in the corpus`);
        } else if (!isScopeAllowed(doc.scope, c.allowed ?? [])) {
            problems.push(`case "${c.id}" labels doc "${docId}" relevant, but its scope ${doc.scope.kind}:${doc.scope.id} is outside the case's allowed scopes`);
        }
    }
    return problems;
}

/** Every coherence problem of `fixture`, in a stable order. Empty when it is a usable benchmark. */
export function validateRecallFixture(fixture: RecallBenchmarkFixture): string[] {
    const problems: string[] = [];
    if (!fixture.name?.trim()) problems.push('fixture name is empty');
    if (!fixture.version?.trim()) problems.push('fixture version is empty');
    const corpus = fixture.corpus ?? [];
    const cases = fixture.cases ?? [];
    if (corpus.length === 0) problems.push('fixture corpus is empty');
    if (cases.length === 0) problems.push('fixture has no cases');
    for (const id of duplicates(corpus.map((d) => d.id))) problems.push(`duplicate corpus doc id "${id}"`);
    for (const id of duplicates(cases.map((c) => c.id))) problems.push(`duplicate case id "${id}"`);
    const corpusById = new Map(corpus.map((d) => [d.id, d] as const));
    for (const c of cases) problems.push(...caseProblems(c, corpusById));
    return problems;
}

/** sha256 hex of the fixture's canonical JSON — stable across key order, changed by any label or text. */
export function recallFixtureDigest(fixture: RecallBenchmarkFixture): string {
    return sha256Hex(canonicalJson(fixture));
}
