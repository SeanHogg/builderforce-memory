/**
 * tests/dense-engine.test.ts — the shared dense primitives: the HNSW graph engine behind both the
 * `HnswIndex` facade and the `VectorIndex` adapter, the injectable level source, and the one `toUnit`.
 */

import { HnswGraph, type GraphPolicy } from '../src/retrieval/dense/hnswGraph.js';
import { hnswIndex } from '../src/retrieval/dense/hnswIndex.js';
import { toUnit, dot, assertVector } from '../src/retrieval/dense/vectorMath.js';
import { HnswIndex, hashedLevels, levelOf } from '../src/retrieval/hnsw.js';
import { toUnit as knowledgeToUnit } from '../src/retrieval/knowledge-index/quantize.js';
import { compareScoreThenId } from '../src/retrieval/order.js';

/** A one-dimensional policy: nearer = smaller |a - b|, every node on layer 0. */
const linePolicy: GraphPolicy<number> = {
    distance: (a, b) => Math.abs(a - b),
    levelOf: () => 0,
    order: (da, ia, db, ib) => compareScoreThenId(-da, ia, -db, ib),
};

function line(count: number): HnswGraph<number> {
    const graph = new HnswGraph<number>(linePolicy, { M: 4, efConstruction: 30 });
    for (let i = 0; i < count; i++) graph.insert(String(i), i);
    return graph;
}

describe('HnswGraph', () => {
    it('finds the nearest nodes, nearest first', () => {
        const graph = line(50);
        const ids = graph.search(17.2, 3, 60).map((m) => graph.idAt(m.node));
        expect(ids).toEqual(['17', '18', '16']);
    });

    it('applies the accept predicate while collecting, so a selective filter still fills k', () => {
        const graph = line(50);
        const even = (node: number) => Number(graph.idAt(node)) % 2 === 0;
        const ids = graph.search(17.2, 3, 60, even).map((m) => graph.idAt(m.node));
        expect(ids).toEqual(['18', '16', '20']);
        expect(graph.search(17.2, 3, 60, () => false)).toEqual([]);
    });

    it('is empty before the first insert, and clear() empties it', () => {
        const graph = new HnswGraph<number>(linePolicy, { M: 4, efConstruction: 30 });
        expect(graph.search(1, 3, 10)).toEqual([]);
        graph.insert('a', 1);
        expect(graph.size).toBe(1);
        graph.clear();
        expect(graph.size).toBe(0);
        expect(graph.entry).toBe(-1);
    });

    it('restores from its own snapshot to an identical graph', () => {
        const graph = line(40);
        const restored = new HnswGraph<number>(linePolicy, { M: 4, efConstruction: 30 }, graph.snapshot());
        expect(restored.view()).toEqual(graph.view());
        graph.insert('x', 20.5);
        restored.insert('x', 20.5);
        expect(restored.view()).toEqual(graph.view());
    });
});

describe('injectable level source', () => {
    const items = Array.from({ length: 60 }, (_, i) => ({ id: `n${i}`, vector: Float32Array.from([Math.cos(i), Math.sin(i), i / 60]) }));

    it('regression: the HnswIndex facade defaults to the sha-256 levelOf, so canonical builds are unchanged', () => {
        const index = HnswIndex.canonicalBuild(items);
        const view = index.graph();
        view.ids.forEach((id, node) => expect(view.neighbours[node]!.length - 1).toBe(levelOf(id, 16)));
    });

    it('the facade accepts another level source', () => {
        const index = HnswIndex.canonicalBuild(items, { levelOf: () => 0 });
        expect(index.graph().neighbours.every((layers) => layers.length === 1)).toBe(true);
    });

    it('the VectorIndex adapter built on hashed levels does not depend on its seed', () => {
        const build = (seed: number) => {
            const index = hnswIndex(3, { seed, levelOf: hashedLevels(16) });
            for (const it of items) index.add(it.id, it.vector);
            return index.serialize().neighbours;
        };
        expect(build(1)).toEqual(build(99));
    });
});

describe('toUnit', () => {
    it('normalises by default and leaves a zero vector at zero', () => {
        expect(Array.from(toUnit([3, 4]))).toEqual([0.6000000238418579, 0.800000011920929]);
        expect(Array.from(toUnit([0, 0]))).toEqual([0, 0]);
    });

    it('copies an already-unit vector as-is within the tolerance option', () => {
        const nearlyUnit = [1.0002, 0];
        expect(toUnit(nearlyUnit)[0]).toBeCloseTo(1, 6);
        expect(toUnit(nearlyUnit, { tolerance: 1e-3 })[0]).toBeCloseTo(1.0002, 6);
    });

    it('regression: the knowledge index keeps its 1e-3 unit tolerance and is safe to map over', () => {
        expect(knowledgeToUnit([1.0002, 0])[0]).toBeCloseTo(1.0002, 6);
        expect([[2, 0], [0, 3]].map(knowledgeToUnit).map((v) => Array.from(v))).toEqual([[1, 0], [0, 1]]);
    });

    it('dot and assertVector', () => {
        expect(dot([1, 2, 3], [4, 5, 6])).toBe(32);
        expect(() => assertVector([1, 2], 3)).toThrow(/dimensions/);
        expect(() => assertVector([1, NaN], 2)).toThrow(/non-finite/);
    });
});
