/**
 * scan.ts — exact mode: the dense tier and `similarPairs` with no graph.
 *
 * Below `exactBelow` cards an HNSW graph costs more to build than it saves, so
 * `compact()` builds none and these replace the walk:
 *
 *   - {@link scanCodes}: an exact integer dot product against every live int8 code,
 *     the best `n` kept with ties on node index (= id order). Same order as the
 *     graph walk's candidates, so the float rerank after it is unchanged.
 *   - {@link exactPairCandidates}: the node pairs `similarPairs` scores. All pairs
 *     while there are at most {@link EXACT_PAIR_BUDGET}; above that, deterministic
 *     sign-bit blocking (see the function), capped at that budget, or at eight pairs a node
 *     where that is more (from 31,250 nodes on).
 */

import { runSteps, type CooperativeBudget, type Steps } from '../../knowledge/cooperative.js';
import { isLiveNode, type Compacted, type IndexState } from './state.js';
import { dotInt8 } from './quantize.js';
import { BinaryHeap } from '../dense/binaryHeap.js';
import { bestFirst, worse, type GraphCandidate } from './traverse.js';

/** The most node pairs `similarPairs` scores in exact mode up to 31,250 nodes; above that it is eight a node ({@link blocking}). */
export const EXACT_PAIR_BUDGET = 250_000;
/** Blocking tables: a pair is a candidate when it shares a bucket in any one of them. */
export const PAIR_BLOCK_TABLES = 8;
/** Sign bits per table (2^bits buckets each). */
export const PAIR_BLOCK_BITS = 10;
/** Within a bucket, each node is paired with at most this many following members (id order). */
export const PAIR_BLOCK_WINDOW = 32;

/** Nodes scanned between two looks at the budget: 64 dot products take well under a millisecond, a clock read per node adds up. */
const SCAN_SLICE = 64;

/** The best `n` live coded nodes by integer dot product with `qc`, pausing when the budget is due. */
export async function scanCodes(state: IndexState, c: Compacted, qc: Int8Array, n: number, budget?: CooperativeBudget): Promise<GraphCandidate[]> {
    if (n <= 0) return [];
    const top = new BinaryHeap<GraphCandidate>(worse);
    let cutoff = -Infinity;
    // A cooperative scan can span edits. Only certify a snapshot in one synchronous pass.
    let complete = !budget && state.docs.size === c.ids.length;
    for (let node = 0; node < c.ids.length; node++) {
        if (budget && node % SCAN_SLICE === 0 && budget.due()) await budget.pause();
        const code = c.codes[node];
        if (!code || (state.verifiedExact !== c && !isLiveNode(state, c, node))) {
            complete = false;
            continue;
        }
        const score = dotInt8(qc, code);
        // Nodes arrive in ascending tie-break order, so an equal score never displaces the root.
        if (score <= cutoff) continue;
        top.push({ node, score });
        if (top.size > n) top.pop();
        if (top.size === n) cutoff = top.peek()!.score;
    }
    if (complete) state.verifiedExact = c;
    return bestFirst(top);
}

/** From this many nodes on, blocking grows with them ({@link blocking}); below it nothing changed since 2026.10.30. */
export const PAIR_BLOCK_GROWS_FROM = 20_000;

/**
 * The sign bits per table and the pair budget for `n` nodes. At {@link PAIR_BLOCK_GROWS_FROM} nodes the first table alone
 * spends {@link EXACT_PAIR_BUDGET}, so the later buckets and tables would never be looked at: from there on the buckets
 * stay at about four nodes and the budget at eight pairs a node.
 */
function blocking(n: number): { bits: number; budget: number } {
    if (n < PAIR_BLOCK_GROWS_FROM) return { bits: PAIR_BLOCK_BITS, budget: EXACT_PAIR_BUDGET };
    return { bits: Math.ceil(Math.log2(n / 4)), budget: Math.max(EXACT_PAIR_BUDGET, n * 8) };
}

/** The dimensions table `t` reads its `bits` sign bits from, spread evenly across `dims`. */
function blockDims(t: number, dims: number, bits: number): number[] {
    const stride = Math.max(1, Math.floor(dims / (PAIR_BLOCK_TABLES * bits)));
    return Array.from({ length: bits }, (_, j) => ((t * bits + j) * stride) % dims);
}

/**
 * Candidate `[lo, hi]` node pairs (lo < hi) among `nodes` (ascending, all coded).
 *
 * When every pair fits in {@link EXACT_PAIR_BUDGET} (about 700 nodes), every pair is
 * a candidate. Above that, each of {@link PAIR_BLOCK_TABLES} tables buckets the nodes
 * by the signs of {@link PAIR_BLOCK_BITS} fixed code dimensions (more from {@link PAIR_BLOCK_GROWS_FROM} nodes on);
 * the closer two cards are, the likelier they share a bucket in at least one table.
 * Inside a bucket a node is paired with its next {@link PAIR_BLOCK_WINDOW} members.
 * Tables run in order, buckets in key order, members in node order, and generation
 * stops at the budget — so the candidates are a pure function of the codes, and the
 * cost is at most `EXACT_PAIR_BUDGET` cosine evaluations, or eight a node where that is more ({@link blocking}).
 */
export const exactPairCandidates = (
    codes: ReadonlyArray<Int8Array | undefined>,
    nodes: readonly number[],
    dims: number,
): Array<[number, number]> => {
    const out: Array<[number, number]> = [];
    runSteps(visitExactPairs(codes, nodes, dims, (lo, hi) => out.push([lo, hi])));
    return out;
};

/** Stream candidates in the same order, pausing between bounded batches of comparisons. */
export function* visitExactPairs(
    codes: ReadonlyArray<Int8Array | undefined>,
    nodes: readonly number[],
    dims: number,
    visit: (lo: number, hi: number) => void,
): Steps<void> {
    const n = nodes.length;
    if ((n * (n - 1)) / 2 <= EXACT_PAIR_BUDGET) {
        for (let i = 0; i < n; i++) {
            for (let j = i + 1; j < n; j++) {
                if ((j - i - 1) % SCAN_SLICE === 0) yield;
                visit(nodes[i]!, nodes[j]!);
            }
        }
        return;
    }
    if (dims <= 0) return;
    const { bits: width, budget } = blocking(n);
    const bucketCount = 2 ** width;
    const ends = new Uint32Array(bucketCount);
    const members = new Uint32Array(n);
    const previous: Array<Uint32Array | Float64Array> = [];
    let emitted = 0;
    for (let t = 0; t < PAIR_BLOCK_TABLES; t++) {
        const bits = blockDims(t, dims, width);
        const rank = yield* rankBuckets(codes, nodes, bits, ends, members);
        // Bound both empty-bucket work and pair comparisons between pauses.
        let start = 0, work = 0;
        for (const stop of ends) {
            if (++work >= SCAN_SLICE) { yield; work = 0; }
            for (let i = start; i < stop; i++) {
                const lo = members[i]!;
                const end = Math.min(stop, i + 1 + PAIR_BLOCK_WINDOW);
                if (work + end - i > SCAN_SLICE) { yield; work = 0; }
                work += end - i;
                candidate: for (let j = i + 1; j < end; j++) {
                    const hi = members[j]!;
                    // Every previous table ran to completion. Each bucket is
                    // stable, so a negative difference implies different buckets.
                    for (let k = 0; k < previous.length; k++) {
                        const prior = previous[k]!;
                        const distance = prior[hi]! - prior[lo]!;
                        if (distance > 0 && distance <= PAIR_BLOCK_WINDOW) continue candidate;
                    }
                    visit(nodes[lo]!, nodes[hi]!);
                    if (++emitted >= budget) return;
                }
            }
            start = stop;
        }
        previous.push(rank);
    }
}

/** Count and order one table. Reuse the bucket key array for each node's final rank. */
function* rankBuckets(
    codes: ReadonlyArray<Int8Array | undefined>,
    nodes: readonly number[],
    bits: readonly number[],
    ends: Uint32Array,
    members: Uint32Array,
): Steps<Uint32Array | Float64Array> {
    const n = nodes.length;
    // Stable counting sort keeps the original ascending bucket and node order.
    // Use positions in nodes, which may be a sparse subset of the index.
    const rank = n + ends.length * PAIR_BLOCK_WINDOW <= 2 ** 32
        ? new Uint32Array(n) : new Float64Array(n);
    ends.fill(0);
    for (let i = 0; i < n; i++) {
        const code = codes[nodes[i]!]!;
        let key = 0;
        for (let bit = 0; bit < bits.length; bit++) {
            key = key * 2 + (code[bits[bit]!]! > 0 ? 1 : 0);
        }
        rank[i] = key;
        ends[key]!++;
        if (i % SCAN_SLICE === 0) yield;
    }
    let offset = 0;
    for (let key = 0; key < ends.length; key++) {
        const count = ends[key]!;
        ends[key] = offset;
        offset += count;
        if (key % SCAN_SLICE === 0) yield;
    }
    for (let i = 0; i < n; i++) {
        const key = rank[i]!;
        const slot = ends[key]!++;
        members[slot] = i;
        // Insert a virtual window of padding between buckets. Two nodes
        // were paired iff their ranks differ by at most one window.
        rank[i] = slot + key * PAIR_BLOCK_WINDOW;
        if (i % SCAN_SLICE === 0) yield;
    }
    return rank;
}
