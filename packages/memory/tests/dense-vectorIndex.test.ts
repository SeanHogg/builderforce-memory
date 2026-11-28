/** Moved from builderforce-webcontainers `tests/vectorIndex.test.ts` (assertions unchanged; runner and imports adapted). */
import { autoIndex, createDenseIndex, deserializeVectorIndex } from '../src/retrieval/dense/denseIndex.js';
import { exactIndex } from '../src/retrieval/dense/exactIndex.js';
import { deserializeHnswIndex, hnswIndex } from '../src/retrieval/dense/hnswIndex.js';
import { BinaryHeap } from '../src/retrieval/dense/binaryHeap.js';
import { toUnit } from '../src/retrieval/dense/vectorMath.js';

/** mulberry32: a tiny seeded RNG so every fixture is reproducible. */
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomUnit(next: () => number, dims: number): Float32Array {
  const v = new Float32Array(dims);
  for (let i = 0; i < dims; i++) v[i] = next() * 2 - 1;
  return toUnit(v);
}

function fixture(count: number, dims: number, seed: number): Array<[string, Float32Array]> {
  const next = rng(seed);
  return Array.from({ length: count }, (_, i) => [`v${i}`, randomUnit(next, dims)] as [string, Float32Array]);
}

describe('BinaryHeap', () => {
  it('pops in comparator order', () => {
    const heap = new BinaryHeap<number>((a, b) => a < b);
    for (const n of [5, 1, 9, 3, 7, 2]) heap.push(n);
    expect(heap.peek()).toBe(1);
    const out: number[] = [];
    while (heap.size > 0) out.push(heap.pop()!);
    expect(out).toEqual([1, 2, 3, 5, 7, 9]);
  });
});

describe('exactIndex', () => {
  it('adds, searches best-first, replaces and removes', () => {
    const index = exactIndex(2);
    index.add('a', [1, 0]);
    index.add('b', [0, 1]);
    index.add('c', [1, 1]);
    expect(index.size).toBe(3);
    expect(index.search([1, 0.1], 2).map((h) => h.id)).toEqual(['a', 'c']);

    index.add('a', [0, 1]); // replace
    expect(index.size).toBe(3);
    expect(index.search([1, 0], 1)[0]!.id).toBe('c');

    expect(index.remove('c')).toBe(true);
    expect(index.remove('c')).toBe(false);
    expect(index.size).toBe(2);
    expect(index.search([1, 0], 5).map((h) => h.id)).not.toContain('c');
  });

  it('normalises, so scores are cosine regardless of vector length', () => {
    const index = exactIndex(2);
    index.add('long', [10, 0]);
    expect(index.search([0.001, 0], 1)[0]!.score).toBeCloseTo(1, 5);
  });

  it('applies the filter during the search', () => {
    const index = exactIndex(2);
    index.add('a', [1, 0]);
    index.add('b', [1, 0.01]);
    expect(index.search([1, 0], 1, (id) => id !== 'a').map((h) => h.id)).toEqual(['b']);
  });

  it('rejects wrong-dimension and non-finite vectors', () => {
    const index = exactIndex(2);
    expect(() => index.add('a', [1, 2, 3])).toThrow(/dimensions/);
    expect(() => index.add('a', [1, Number.NaN])).toThrow(/non-finite/);
  });

  it('round-trips through serialize / deserializeVectorIndex', () => {
    const index = exactIndex(8);
    for (const [id, v] of fixture(20, 8, 3)) index.add(id, v);
    const restored = deserializeVectorIndex(structuredClone(index.serialize()));
    expect(restored.kind).toBe('exact');
    expect(restored.size).toBe(20);
    const q = fixture(1, 8, 99)[0]![1];
    expect(restored.search(q, 5)).toEqual(index.search(q, 5));
  });
});

describe('hnswIndex', () => {
  it('reaches recall@10 >= 0.95 against the exact index on 5k seeded vectors', () => {
    const dims = 16;
    const data = fixture(5000, dims, 42);
    const exact = exactIndex(dims);
    const hnsw = hnswIndex(dims, { M: 16, efConstruction: 200, efSearch: 100, seed: 7 });
    for (const [id, v] of data) {
      exact.add(id, v);
      hnsw.add(id, v);
    }
    const next = rng(1234);
    const queries = 100;
    let hit = 0;
    for (let i = 0; i < queries; i++) {
      const q = randomUnit(next, dims);
      const truth = new Set(exact.search(q, 10).map((h) => h.id));
      for (const h of hnsw.search(q, 10)) if (truth.has(h.id)) hit++;
    }
    expect(hit / (queries * 10)).toBeGreaterThanOrEqual(0.95);
  }, 120_000);

  it('is deterministic for a seed and insertion order', () => {
    const data = fixture(300, 8, 5);
    const build = () => {
      const index = hnswIndex(8, { seed: 11, efSearch: 40 });
      for (const [id, v] of data) index.add(id, v);
      return index;
    };
    const q = fixture(1, 8, 77)[0]![1];
    expect(build().search(q, 10)).toEqual(build().search(q, 10));
    expect(build().serialize().neighbours).toEqual(build().serialize().neighbours);
  });

  it('finds an exact match first, and add of an existing id replaces it', () => {
    const data = fixture(200, 8, 8);
    const index = hnswIndex(8, { efSearch: 200 });
    for (const [id, v] of data) index.add(id, v);
    expect(index.search(data[17]![1], 1)[0]!.id).toBe('v17');
    index.add('v17', data[18]![1]);
    expect(index.size).toBe(200);
    expect(index.search(data[18]![1], 2).map((h) => h.id).sort()).toEqual(['v17', 'v18']);
  });

  it('removes by tombstone, never returns removed ids, and compact() drops the tombstones', () => {
    const data = fixture(300, 8, 9);
    const index = hnswIndex(8, { efSearch: 300, compactRatio: 10 }); // auto-compaction off
    for (const [id, v] of data) index.add(id, v);
    for (let i = 0; i < 300; i += 2) expect(index.remove(`v${i}`)).toBe(true);
    expect(index.remove('v0')).toBe(false);
    expect(index.size).toBe(150);
    expect(index.tombstones).toBe(150);
    const q = data[0]![1];
    const before = index.search(q, 20);
    expect(before.every((h) => Number(h.id.slice(1)) % 2 === 1)).toBe(true);
    expect(before).toHaveLength(20);

    index.compact();
    expect(index.tombstones).toBe(0);
    expect(index.size).toBe(150);
    expect(index.search(data[41]![1], 1)[0]!.id).toBe('v41');
    expect(index.search(q, 20).map((h) => h.id)).toEqual(before.map((h) => h.id));
  });

  it('compacts by itself once tombstones pass compactRatio', () => {
    const data = fixture(100, 8, 10);
    const index = hnswIndex(8, { compactRatio: 0.3 });
    for (const [id, v] of data) index.add(id, v);
    for (let i = 0; i < 40; i++) index.remove(`v${i}`);
    expect(index.tombstones).toBeLessThan(40);
    expect(index.size).toBe(60);
  });

  it('empties cleanly when every vector is removed, and accepts new ones after', () => {
    const index = hnswIndex(2);
    index.add('a', [1, 0]);
    index.remove('a');
    expect(index.size).toBe(0);
    expect(index.search([1, 0], 3)).toEqual([]);
    index.add('b', [0, 1]);
    expect(index.search([0, 1], 3).map((h) => h.id)).toEqual(['b']);
  });

  it('applies the filter during the search and still returns k hits', () => {
    const data = fixture(400, 8, 12);
    const index = hnswIndex(8, { efSearch: 50 });
    const exact = exactIndex(8);
    for (const [id, v] of data) {
      index.add(id, v);
      exact.add(id, v);
    }
    const onlyThirds = (id: string) => Number(id.slice(1)) % 3 === 0;
    const q = fixture(1, 8, 55)[0]![1];
    const got = index.search(q, 10, onlyThirds);
    expect(got).toHaveLength(10);
    expect(got.every((h) => onlyThirds(h.id))).toBe(true);
    const truth = new Set(exact.search(q, 10, onlyThirds).map((h) => h.id));
    expect(got.filter((h) => truth.has(h.id)).length).toBeGreaterThanOrEqual(9);
    expect(index.search(q, 5, () => false)).toEqual([]);
  });

  it('round-trips through serialize / deserialize, tombstones and RNG included', () => {
    const data = fixture(250, 8, 13);
    const index = hnswIndex(8, { seed: 3, efSearch: 60, compactRatio: 10 });
    for (const [id, v] of data) index.add(id, v);
    for (let i = 0; i < 250; i += 5) index.remove(`v${i}`);

    const snapshot = structuredClone(index.serialize());
    const restored = deserializeHnswIndex(snapshot, { compactRatio: 10 });
    expect(restored.kind).toBe('hnsw');
    expect(restored.size).toBe(index.size);
    expect(restored.tombstones).toBe(index.tombstones);
    const next = rng(21);
    for (let i = 0; i < 20; i++) {
      const q = randomUnit(next, 8);
      expect(restored.search(q, 10)).toEqual(index.search(q, 10));
    }

    // Inserts after a restore continue the same level sequence as the original.
    const extra = fixture(30, 8, 14).map(([id, v]) => [`x${id}`, v] as [string, Float32Array]);
    for (const [id, v] of extra) {
      index.add(id, v);
      restored.add(id, v);
    }
    expect(restored.serialize().neighbours).toEqual(index.serialize().neighbours);
    expect(deserializeVectorIndex(index.serialize()).kind).toBe('hnsw');
  });

  it('refuses a snapshot that does not match its dimensions', () => {
    const index = hnswIndex(4);
    index.add('a', [1, 0, 0, 0]);
    expect(() => deserializeHnswIndex({ ...index.serialize(), vectors: new Float32Array(3) })).toThrow(/dimensions/);
  });
});

describe('autoIndex / createDenseIndex', () => {
  it('stays exact up to the threshold, then rebuilds once into HNSW with the same results', () => {
    const data = fixture(60, 8, 15);
    const auto = autoIndex(8, 50, { efSearch: 200 });
    const exact = exactIndex(8);
    for (const [id, v] of data.slice(0, 50)) {
      auto.add(id, v);
      exact.add(id, v);
    }
    expect(auto.kind).toBe('exact'); // at the threshold, not above it
    const [, v50] = data[50]!;
    auto.add('v50', v50);
    exact.add('v50', v50);
    expect(auto.kind).toBe('hnsw');
    expect(auto.size).toBe(51);
    for (const [id, v] of data.slice(51)) {
      auto.add(id, v);
      exact.add(id, v);
    }
    expect(auto.kind).toBe('hnsw'); // never switches back
    const next = rng(31);
    for (let i = 0; i < 10; i++) {
      const q = randomUnit(next, 8);
      expect(auto.search(q, 10).map((h) => h.id)).toEqual(exact.search(q, 10).map((h) => h.id));
    }
  });

  it('createDenseIndex honours the choice', () => {
    expect(createDenseIndex(4).kind).toBe('exact'); // auto, below threshold
    expect(createDenseIndex(4, { index: 'exact' }).kind).toBe('exact');
    expect(createDenseIndex(4, { index: 'hnsw' }).kind).toBe('hnsw');
    const custom = exactIndex(4);
    expect(createDenseIndex(4, { index: custom })).toBe(custom);
    const auto = createDenseIndex(2, { index: 'auto', indexThreshold: 1 });
    auto.add('a', [1, 0]);
    auto.add('b', [0, 1]);
    expect(auto.kind).toBe('hnsw');
  });
});
