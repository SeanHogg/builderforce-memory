/**
 * traverse.ts — HNSW search over the CSR graph with integer scores.
 *
 * Greedy descent through the upper layers, then a bounded best-first beam on the
 * base layer. Scores are int8 dot products (exact integers), and equal scores
 * break on node index (= id order), so the candidates are bit-identical on every
 * platform for the same codes and query code.
 *
 * Lean mode stores no code for most nodes; `ensure` is called with the nodes about
 * to be scored so the caller can recompute their codes first. It is awaited only
 * when it returns a promise, so the non-lean walk never yields.
 */

import { BinaryHeap } from '../dense/binaryHeap.js';
import { neighboursOf, type CsrGraph } from './csr.js';

export interface GraphScorer {
    /** The node's score against the query; higher is nearer. */
    score(node: number): number;
    /** Make codes available for `nodes` before they are scored (lean mode). */
    ensure?(nodes: number[]): Promise<void> | undefined;
}

export interface GraphCandidate {
    node: number;
    score: number;
}

/** Higher score first, then lower node index. */
export function before(a: GraphCandidate, b: GraphCandidate): boolean {
    return a.score > b.score || (a.score === b.score && a.node < b.node);
}

/** The reverse of {@link before}: `a` is worse than `b`. Roots a heap whose top is the worst kept candidate. */
export const worse = (a: GraphCandidate, b: GraphCandidate): boolean => before(b, a);

/** The heap's candidates, best first. */
export function bestFirst(heap: BinaryHeap<GraphCandidate>): GraphCandidate[] {
    return heap.toArray().sort((a, b) => (before(a, b) ? -1 : 1));
}

/** The scorer's `ensure`, or `undefined` when there is nothing to wait for. */
function ensure(scorer: GraphScorer, nodes: number[]): Promise<void> | undefined {
    if (!scorer.ensure || nodes.length === 0) return undefined;
    return scorer.ensure(nodes);
}

/** The best `ef` nodes for the query, in {@link before} order. */
export async function searchGraph(graph: CsrGraph, scorer: GraphScorer, ef: number): Promise<GraphCandidate[]> {
    if (graph.entry < 0 || graph.layers.length === 0 || ef <= 0) return [];
    { const p = ensure(scorer, [graph.entry]); if (p) await p; }
    let ep: GraphCandidate = { node: graph.entry, score: scorer.score(graph.entry) };

    for (let l = graph.layers.length - 1; l > 0; l--) {
        let improved = true;
        while (improved) {
            improved = false;
            const nbs = Array.from(neighboursOf(graph.layers[l]!, ep.node));
            const p = ensure(scorer, nbs);
            if (p) await p;
            for (const node of nbs) {
                const c = { node, score: scorer.score(node) };
                if (before(c, ep)) {
                    ep = c;
                    improved = true;
                }
            }
        }
    }

    const base = graph.layers[0]!;
    const visited = new Set<number>([ep.node]);
    const frontier = new BinaryHeap<GraphCandidate>(before);
    const results = new BinaryHeap<GraphCandidate>(worse);
    frontier.push(ep);
    results.push(ep);
    while (frontier.size > 0) {
        const cur = frontier.pop()!;
        if (results.size >= ef && before(results.peek()!, cur)) break;
        const fresh = Array.from(neighboursOf(base, cur.node)).filter((node) => !visited.has(node));
        for (const node of fresh) visited.add(node);
        const p = ensure(scorer, fresh);
        if (p) await p;
        for (const node of fresh) {
            const c = { node, score: scorer.score(node) };
            if (results.size < ef || before(c, results.peek()!)) {
                frontier.push(c);
                results.push(c);
                if (results.size > ef) results.pop();
            }
        }
    }
    return bestFirst(results);
}
