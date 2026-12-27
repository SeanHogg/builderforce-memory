/**
 * pairs.ts — near-duplicate pairs over the int8 codes (the Duplication lens,
 * review-time entity resolution, contradiction candidates).
 *
 * Graph mode: near-duplicates are each other's nearest neighbours, so the candidate
 * pairs are the compacted graph's edges on every layer rather than all n² pairs.
 * Exact mode (no graph): {@link exactPairCandidates} — all pairs while they fit
 * `EXACT_PAIR_BUDGET`, deterministic sign-bit blocking above it, never more
 * than its budget. Similarity is {@link cosineInt8} (exact integers,
 * correctly-rounded sqrt/division). The order is total: similarity (quantized
 * 1e-4) descending, then `a`, then `b`, and `a < b` by id in every pair.
 *
 * Cards not yet compacted, and lean-mode nodes whose codes were dropped, are not
 * paired until the next compaction (no call here ever embeds).
 *
 * Written as steps, so the same body serves `similarPairs` in one go and
 * `similarPairsCooperative` in pauses.
 */

import { compareIds, quantizeScore, DENSE_SCORE_QUANTUM } from '../order.js';
import type { Steps } from '../../knowledge/cooperative.js';
import { BinaryHeap } from '../dense/binaryHeap.js';
import type { SimilarPair } from './types.js';
import { isLiveNode, type Compacted, type IndexState } from './state.js';
import { cosineInt8, normInt8 } from './quantize.js';
import { visitExactPairs } from './scan.js';

export interface SimilarPairsOptions {
    minSimilarity: number;
    maxPairs: number;
    idPrefix?: string;
}

/** Stream graph edges. Reciprocal edges and upper layers can repeat a pair. */
function* visitGraphPairs(
    c: Compacted, usable: (node: number) => boolean, visit: (lo: number, hi: number) => void,
): Steps<void> {
    // Walk the CSR rows directly. Sparse upper layers contain only a subset
    // of nodes, so probing every node on each layer wastes binary searches.
    for (const layer of c.graph.layers) {
        for (let row = 0; row + 1 < layer.offsets.length; row++) {
            yield;
            const a = layer.nodes?.[row] ?? row;
            if (!usable(a)) continue;
            const end = layer.offsets[row + 1]!;
            for (let i = layer.offsets[row]!; i < end; i++) {
                const b = layer.neighbours[i]!;
                if (b === a || !usable(b)) continue;
                visit(Math.min(a, b), Math.max(a, b));
            }
        }
    }
}

/** A pair with its quantized similarity, which orders it. */
type RankedPair = SimilarPair & { q: number; key: number };
/** Negative when `x` comes before `y`. */
const comparePairs = (x: RankedPair, y: RankedPair): number => (y.q - x.q) || compareIds(x.a, y.a) || compareIds(x.b, y.b);
/** Pairs compared between two steps. */
const PAIR_SLICE = 64;

/** The pairs of `state`, best first, in small steps. */
export function* similarPairSteps(state: IndexState, opts: SimilarPairsOptions): Steps<SimilarPair[]> {
    const c = state.compacted;
    if (!c || opts.maxPairs <= 0) return [];
    const prefix = opts.idPrefix ?? '';
    const usable = (node: number) =>
        !!c.codes[node] && c.ids[node]!.startsWith(prefix) && isLiveNode(state, c, node);
    const best = new BinaryHeap<RankedPair>((x, y) => comparePairs(x, y) > 0);
    // A discarded pair cannot beat the cutoff later. Only pairs still on the
    // heap need deduplication, and the exact enumerator already emits unique pairs.
    const retained = c.mode === 'exact' ? undefined : new Set<number>();
    const norms = new Float64Array(c.ids.length).fill(-1);
    const normOf = (node: number): number => (norms[node]! >= 0 ? norms[node]! : (norms[node] = normInt8(c.codes[node]!)));
    const visit = (lo: number, hi: number) => {
        const key = lo * c.ids.length + hi;
        if (retained?.has(key)) return;
        const similarity = cosineInt8(c.codes[lo]!, c.codes[hi]!, normOf(lo), normOf(hi));
        if (similarity < opts.minSimilarity) return;
        const q = quantizeScore(similarity, DENSE_SCORE_QUANTUM);
        const worst = best.peek();
        if (worst && best.size >= opts.maxPairs && q < worst.q) return;
        const pair = { a: c.ids[lo]!, b: c.ids[hi]!, similarity, q, key };
        if (worst && best.size >= opts.maxPairs && comparePairs(pair, worst) >= 0) return;
        best.push(pair);
        retained?.add(key);
        if (best.size > opts.maxPairs) {
            const removed = best.pop()!;
            retained?.delete(removed.key);
        }
    };
    if (c.mode === 'exact') {
        const nodes: number[] = [];
        for (let node = 0; node < c.ids.length; node++) {
            if (usable(node)) nodes.push(node);
            yield;
        }
        yield* visitExactPairs(c.codes, nodes, state.dims, visit);
    } else {
        yield* visitGraphPairs(c, usable, visit);
    }
    // Taken out worst first, in steps: a review keeps every pair, and sorting them is one block.
    const pairs = new Array<SimilarPair>(best.size);
    for (let i = pairs.length - 1; i >= 0; i--) {
        const { a, b, similarity } = best.pop()!;
        pairs[i] = { a, b, similarity };
        if (i % PAIR_SLICE === 0) yield;
    }
    return pairs;
}
