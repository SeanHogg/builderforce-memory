/** Moved from builderforce-webcontainers `tests/knowledgeMemory-index.test.ts` (assertions unchanged; runner and imports adapted). */
import { createKnowledgeMemory } from '../src/knowledge-memory/knowledgeMemory.js';
import { createMemoryKnowledgePersistence } from '../src/knowledge-memory/persistence.js';
import { exactIndex } from '../src/retrieval/dense/exactIndex.js';
import { tokenize } from '../src/similarity/index.js';
import type { TextEmbedder } from '../src/retrieval/embedder.js';
import type { VectorIndex } from '../src/retrieval/dense/vectorIndex.js';

function fakeEmbedder(fingerprint = 'fake/64', dims = 64): TextEmbedder {
  return {
    dimensions: dims,
    fingerprint,
    async embed(text: string) {
      const v = new Float32Array(dims);
      for (const t of tokenize(text)) {
        let h = 2166136261;
        for (let i = 0; i < t.length; i++) h = Math.imul(h ^ t.charCodeAt(i), 16777619);
        v[(h >>> 0) % dims]! += 1;
      }
      return v;
    },
  };
}

/** An exact index that records what the knowledge layer does to it. */
function spyIndex(dims = 64): VectorIndex & { added: string[]; removed: string[] } {
  const inner = exactIndex(dims);
  const added: string[] = [];
  const removed: string[] = [];
  return {
    kind: 'exact',
    dimensions: dims,
    added,
    removed,
    get size() {
      return inner.size;
    },
    add(id, vector) {
      added.push(id);
      inner.add(id, vector);
    },
    remove(id) {
      removed.push(id);
      return inner.remove(id);
    },
    search: (q, k, f) => inner.search(q, k, f),
    serialize: () => inner.serialize(),
  };
}

const LABELLED = [
  ['cats', 'cats purr and sleep on warm sofas all afternoon', { topic: 'pets' }],
  ['dogs', 'dogs bark and fetch sticks in the park every morning', { topic: 'pets' }],
  ['bread', 'sourdough bread needs flour water salt and a long ferment', { topic: 'food' }],
  ['soup', 'tomato soup simmers with basil garlic and olive oil', { topic: 'food' }],
  ['rust', 'rust ownership borrows values without copying memory', { topic: 'code' }],
  ['ts', 'typescript infers types from structural shapes in code', { topic: 'code' }],
  ['moon', 'the moon orbits earth and pulls the ocean tides', { topic: 'space' }],
  ['mars', 'mars rovers drill rock and search for ancient water', { topic: 'space' }],
  ['jazz', 'jazz musicians improvise over chord changes on stage', { topic: 'music' }],
  ['bach', 'bach wrote fugues for organ and harpsichord', { topic: 'music' }],
] as const;

async function labelled(options: Parameters<typeof createKnowledgeMemory>[0]) {
  const mem = createKnowledgeMemory(options);
  for (const [id, text, metadata] of LABELLED) await mem.ingest({ id, text, metadata: { ...metadata } });
  return mem;
}

describe('knowledge memory dense index', () => {
  it('defaults to auto: exact below the threshold', async () => {
    const mem = await labelled({ embedder: fakeEmbedder() });
    expect(mem.indexKind()).toBe('exact');
  });

  it('regression: the auto switch to HNSW is invisible - same top results as exact on the labelled set', async () => {
    const exact = await labelled({ embedder: fakeEmbedder(), index: 'exact' });
    const auto = await labelled({ embedder: fakeEmbedder(), index: 'auto', indexThreshold: 4, hnsw: { efSearch: 200 } });
    const hnsw = await labelled({ embedder: fakeEmbedder(), index: 'hnsw', hnsw: { efSearch: 200 } });
    expect(exact.indexKind()).toBe('exact');
    expect(auto.indexKind()).toBe('hnsw');
    expect(hnsw.indexKind()).toBe('hnsw');
    for (const query of ['fugues for organ', 'water on mars', 'bread flour ferment', 'types in code', 'dogs bark']) {
      const want = (await exact.retrieve(query, { topK: 5 })).map((h) => [h.chunkId, h.score]);
      expect((await auto.retrieve(query, { topK: 5 })).map((h) => [h.chunkId, h.score])).toEqual(want);
      expect((await hnsw.retrieve(query, { topK: 5 })).map((h) => [h.chunkId, h.score])).toEqual(want);
    }
  });

  it('regression: metadata filters, kinds and filter functions still apply through the index', async () => {
    const exact = await labelled({ embedder: fakeEmbedder(), index: 'exact' });
    const hnsw = await labelled({ embedder: fakeEmbedder(), index: 'hnsw', hnsw: { efSearch: 200 } });
    const opts = { topK: 10, filter: { topic: 'food' } };
    const got = await hnsw.retrieve('bread soup garlic', opts);
    expect(got.length).toBeGreaterThan(0);
    expect(got.every((h) => h.metadata.topic === 'food')).toBe(true);
    expect(got.map((h) => h.chunkId)).toEqual((await exact.retrieve('bread soup garlic', opts)).map((h) => h.chunkId));
    const byFn = await hnsw.retrieve('moon mars', { topK: 10, filter: (d) => d.id === 'mars' });
    expect(byFn.map((h) => h.source.sourceId)).toEqual(['mars']);
  });

  it('incremental update and delete reach the index', async () => {
    const index = spyIndex();
    const mem = createKnowledgeMemory({ embedder: fakeEmbedder(), index });
    await mem.ingest({ id: 'd', text: 'alpha beta gamma' });
    expect(index.added).toEqual(['d#0']);
    expect(index.size).toBe(1);

    expect((await mem.ingest({ id: 'd', text: 'alpha beta gamma' })).status).toBe('unchanged');
    expect(index.added).toEqual(['d#0']); // nothing re-indexed

    expect((await mem.ingest({ id: 'd', text: 'delta epsilon zeta' })).status).toBe('updated');
    expect(index.removed).toEqual(['d#0']);
    expect(index.added).toEqual(['d#0', 'd#0']);
    expect(index.size).toBe(1);
    expect((await mem.retrieve('delta epsilon', { topK: 1 }))[0]!.text).toContain('delta');

    await mem.remove('d');
    expect(index.removed).toEqual(['d#0', 'd#0']);
    expect(index.size).toBe(0);
    expect(await mem.retrieve('delta', { topK: 3 })).toEqual([]);
  });

  it('regression: compact() retention removes chunks from the dense index', async () => {
    const index = spyIndex();
    const mem = createKnowledgeMemory({ embedder: fakeEmbedder(), index, now: () => 1_000_000 });
    await mem.ingest({ id: 'old', text: 'ancient scroll text', updatedAt: 0 });
    await mem.ingest({ id: 'new', text: 'fresh scroll text', updatedAt: 999_999 });
    await mem.compact({ maxAgeMs: 1000 });
    expect(index.size).toBe(1);
    expect((await mem.retrieve('scroll', { topK: 5 })).map((h) => h.source.sourceId)).toEqual(['new']);
  });

  it('regression: load() rebuilds the index from persisted docs and never indexes a stale fingerprint', async () => {
    const persistence = createMemoryKnowledgePersistence();
    const writer = createKnowledgeMemory({ embedder: fakeEmbedder('fake/64'), persistence });
    await writer.ingest({ id: 'a', text: 'persisted knowledge about whales' });
    await writer.ingest({ id: 'b', text: 'more persisted knowledge about sharks' });

    const sameSpace = spyIndex();
    const reader = createKnowledgeMemory({ embedder: fakeEmbedder('fake/64'), persistence, index: sameSpace });
    expect(await reader.load()).toEqual({ restored: 2, stale: [] });
    expect(sameSpace.size).toBe(2);
    expect((await reader.retrieve('whales', { topK: 1 }))[0]!.source.sourceId).toBe('a');

    const otherSpace = spyIndex();
    const other = createKnowledgeMemory({ embedder: fakeEmbedder('other/64'), persistence, index: otherSpace });
    const loaded = await other.load();
    expect(loaded.restored).toBe(0);
    expect(loaded.stale.sort()).toEqual(['a', 'b']);
    expect(otherSpace.size).toBe(0);
    expect(otherSpace.added).toEqual([]);
  });

  it('regression: load() twice does not duplicate vectors in the index', async () => {
    const persistence = createMemoryKnowledgePersistence();
    const writer = createKnowledgeMemory({ embedder: fakeEmbedder(), persistence });
    await writer.ingest({ id: 'a', text: 'one two three' });
    const index = spyIndex();
    const mem = createKnowledgeMemory({ embedder: fakeEmbedder(), persistence, index });
    await mem.load();
    await mem.load();
    expect(index.size).toBe(1);
  });
});
