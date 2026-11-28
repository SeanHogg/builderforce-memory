/**
 * tests/hybrid-rank.test.ts — the hybrid pipeline's arm-level stage (`rankArms`), and the options
 * `hybridRetrieve` gained when the knowledge memory moved onto it: a candidate filter applied in
 * both arms, a per-arm pool, and the rerank hook.
 */

import { hybridRetrieve, hybridRetrieveAsync } from '../src/retrieval/HybridRetriever.js';
import { rankArms, rankArmsReranked } from '../src/retrieval/hybridRank.js';
import { decayWeight, calculateTemporalDecayMultiplier } from '../src/retrieval/decay.js';
import type { RetrievalCandidate } from '../src/retrieval/hybridTypes.js';

const v = (...n: number[]) => Float32Array.from(n);

const CANDIDATES: RetrievalCandidate[] = [
    { id: 'a', text: 'invoice refund payment', vector: v(1, 0, 0) },
    { id: 'b', text: 'invoice billing statement', vector: v(0.9, 0.1, 0) },
    { id: 'c', text: 'kubernetes pod deployment', vector: v(0, 1, 0) },
    { id: 'd', text: 'password reset login', vector: v(0, 0, 1) },
];

const QUERY = { text: 'invoice', vector: v(1, 0, 0) };

describe('hybridRetrieve options', () => {
    it('regression: with no new options the ranking is unchanged', () => {
        const hits = hybridRetrieve(QUERY, CANDIDATES, { topK: 4, rerank: false });
        expect(hits.slice(0, 2).map((h) => h.id)).toEqual(['a', 'b']);
        expect(hits).toHaveLength(4);
    });

    it('filter excludes a candidate from BOTH arms', () => {
        const hits = hybridRetrieve(QUERY, CANDIDATES, { topK: 4, rerank: false, filter: (c) => c.id !== 'a' });
        expect(hits.map((h) => h.id)).not.toContain('a');
        expect(hits[0]!.id).toBe('b');
    });

    it('candidatePool caps each arm before fusion', () => {
        // The pool of 1 keeps only the top dense hit (a) and the top sparse hit (a): nothing else is fused in.
        const hits = hybridRetrieve(QUERY, CANDIDATES, { topK: 4, rerank: false, candidatePool: 1 });
        expect(hits.map((h) => h.id)).toEqual(['a']);
    });
});

describe('hybridRetrieveAsync', () => {
    it('hands the rerank hook a topK x 4 window and cuts its result to topK', async () => {
        let seen = 0;
        const hits = await hybridRetrieveAsync(QUERY, CANDIDATES, {
            topK: 1,
            rerank: false,
            reranker: (_q, items) => {
                seen = items.length;
                return [...items].reverse();
            },
        });
        expect(seen).toBe(4); // the window (min of 4 x topK and the fused set)
        expect(hits).toHaveLength(1);
        expect(hits[0]!.id).not.toBe('a'); // the hook promoted another hit
    });

    it('without a hook it equals hybridRetrieve', async () => {
        const sync = hybridRetrieve(QUERY, CANDIDATES, { topK: 3 });
        const viaAsync = await hybridRetrieveAsync(QUERY, CANDIDATES, { topK: 3 });
        expect(viaAsync).toEqual(sync);
    });

    it('project maps hits before the hook sees them', async () => {
        const out = await hybridRetrieveAsync(QUERY, CANDIDATES, {
            topK: 2,
            rerank: false,
            project: (hit) => hit.id.toUpperCase(),
            reranker: (_q, items) => items,
        });
        expect(out).toEqual(['A', 'B']);
    });
});

describe('rankArms', () => {
    const byId = new Map(CANDIDATES.map((c) => [c.id, c]));
    const candidateOf = (id: string) => byId.get(id)!;

    it('fuses already-ranked arms with RRF', () => {
        const hits = rankArms(
            { dense: [{ id: 'b', score: 0.9 }, { id: 'a', score: 0.8 }], sparse: [{ id: 'b', score: 3 }, { id: 'c', score: 1 }] },
            candidateOf, undefined, { topK: 3 },
        );
        expect(hits.map((h) => h.id)).toEqual(['b', 'a', 'c']);
    });

    it('returns nothing when both arms are empty', () => {
        expect(rankArms({ dense: [], sparse: [] }, candidateOf, undefined)).toEqual([]);
    });

    it('applies the recency signal from the candidate timestamp', () => {
        const now = 10 * 86_400_000;
        const arms = { dense: [{ id: 'old', score: 1 }, { id: 'new', score: 0.9 }], sparse: [] };
        const stamped = (id: string): RetrievalCandidate => ({ id, text: id, timestamp: id === 'old' ? 0 : now });
        const plain = rankArms(arms, stamped, undefined, { topK: 2 });
        expect(plain.map((h) => h.id)).toEqual(['old', 'new']);
        const decayed = rankArms(arms, stamped, undefined, { topK: 2, recencyHalfLifeDays: 1, now });
        expect(decayed.map((h) => h.id)).toEqual(['new', 'old']);
    });

    it('rankArmsReranked projects and applies the hook', async () => {
        const out = await rankArmsReranked<string>(
            { dense: [{ id: 'a', score: 1 }, { id: 'b', score: 0.5 }], sparse: [] },
            candidateOf,
            { text: 'q' },
            { topK: 1, rerank: false, project: (h) => h.id, reranker: (_q, items) => [...items].reverse() },
        );
        expect(out).toEqual(['b']);
    });
});

describe('decayWeight', () => {
    it('is the millisecond form of the day-based half-life factor', () => {
        const day = 86_400_000;
        expect(decayWeight(0, 7 * day)).toBe(1);
        expect(decayWeight(7 * day, 7 * day)).toBeCloseTo(0.5, 12);
        expect(decayWeight(14 * day, 7 * day)).toBeCloseTo(0.25, 12);
        expect(decayWeight(3 * day, 7 * day)).toBeCloseTo(calculateTemporalDecayMultiplier({ ageInDays: 3, halfLifeDays: 7 }), 12);
    });

    it('does not decay without a usable half-life, and treats a future age as zero', () => {
        expect(decayWeight(1e12, 0)).toBe(1);
        expect(decayWeight(1e12, Number.NaN)).toBe(1);
        expect(decayWeight(-5, 1000)).toBe(1);
    });
});
