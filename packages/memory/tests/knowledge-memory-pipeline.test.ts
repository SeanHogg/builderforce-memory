/**
 * tests/knowledge-memory-pipeline.test.ts — the knowledge memory on memory's shared pipeline:
 * retrieval through `rankArmsReranked`, context through `assembleContext`, one embedder type,
 * and the content hash it persists.
 */

import { createKnowledgeMemory } from '../src/knowledge-memory/index.js';
import { hashText, hashText64 } from '../src/ingest/hash.js';
import { createMemoryKnowledgePersistence } from '../src/knowledge-memory/persistence.js';
import { tokenize } from '../src/similarity/index.js';
import type { TextEmbedder } from '../src/retrieval/embedder.js';

function embedder(dims = 32): TextEmbedder & { calls: string[] } {
    const calls: string[] = [];
    return {
        dimensions: dims,
        fingerprint: `pipe/${dims}`,
        calls,
        async embed(text: string) {
            calls.push(text);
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

const DAY = 86_400_000;

async function seeded(now = 100 * DAY) {
    const mem = createKnowledgeMemory({ embedder: embedder(), now: () => now });
    // Identical text; ids chosen so the plain tie-break (id order) puts the OLD document first.
    await mem.ingest({ id: 'a-old', text: 'quarterly invoice refund policy', updatedAt: 0, metadata: { team: 'fin' } });
    await mem.ingest({ id: 'b-new', text: 'quarterly invoice refund policy', updatedAt: now, metadata: { team: 'ops' } });
    await mem.ingest({ id: 'other', text: 'kubernetes pod deployment rollout', updatedAt: now, metadata: { team: 'ops' } });
    return mem;
}

describe('knowledge memory on the shared hybrid pipeline', () => {
    it('regression: recency decay re-orders otherwise identical documents (memory decay semantics)', async () => {
        const mem = await seeded();
        const plain = await mem.retrieve('invoice refund', { topK: 2 });
        expect(plain.map((h) => h.source.sourceId)).toEqual(['a-old', 'b-new']);
        const decayed = await mem.retrieve('invoice refund', { topK: 2, recencyHalfLifeDays: 10 });
        expect(decayed[0]!.source.sourceId).toBe('b-new');
    });

    it('regression: the metadata filter applies to both arms', async () => {
        const mem = await seeded();
        const hits = await mem.retrieve('invoice refund policy', { topK: 5, filter: { team: 'fin' } });
        expect(hits.map((h) => h.source.sourceId)).toEqual(['a-old']);
        const none = await mem.retrieve('invoice refund policy', { topK: 5, kinds: ['source'] });
        expect(none).toEqual([]);
    });

    it('regression: the rerank hook sees the fused window and its result is cut to topK', async () => {
        const mem = await seeded();
        let seen = 0;
        const hits = await mem.retrieve('invoice refund', {
            topK: 1,
            rerank: (_q, items) => {
                seen = items.length;
                return [...items].reverse();
            },
        });
        expect(seen).toBeGreaterThan(1);
        expect(hits).toHaveLength(1);
    });

    it('candidatePool bounds each arm', async () => {
        const mem = await seeded();
        const hits = await mem.retrieve('invoice refund policy', { topK: 5, candidatePool: 1 });
        expect(hits.length).toBeLessThanOrEqual(2);
    });

    it('assembleContext numbers citations through the shared formatter and dedups identical text', async () => {
        const mem = await seeded();
        const ctx = await mem.assembleContext('invoice refund policy', { topK: 3, tokenBudget: 500 });
        expect(ctx.text.startsWith('[1] ')).toBe(true);
        expect(ctx.text).toMatch(/\[1\] (a-old|b-new) v1 §0\n/);
        expect(ctx.duplicatesRemoved).toBeGreaterThanOrEqual(1); // old and new hold the same text
        expect(ctx.citations).toHaveLength(ctx.hits.length);
    });

    it('regression: persists the shared hashText content hash', async () => {
        const mem = createKnowledgeMemory({ embedder: embedder() });
        await mem.ingest({ id: 'd', text: 'hello   world' });
        expect(mem.get('d')!.contentHash).toBe(hashText64('hello world'));
        expect(mem.get('d')!.chunks[0]!.hash).toBe(hashText('hello world'));
    });

    it('regression: a doc persisted with the legacy 16-char hash re-ingests unchanged at the same version', async () => {
        const persistence = createMemoryKnowledgePersistence();
        const first = createKnowledgeMemory({ embedder: embedder(), persistence });
        await first.ingest({ id: 'd', text: 'legacy persisted document' });
        const stored = (await persistence.load())[0]!;
        // The webcontainers `contentHash` of this text, as an old store holds it (a literal, not recomputed).
        expect(stored.contentHash).toBe('c945ce108d5ca0d7');

        const restored = createKnowledgeMemory({ embedder: embedder(), persistence });
        await restored.load();
        const r = await restored.ingest({ id: 'd', text: 'legacy persisted document' });
        expect(r.status).toBe('unchanged');
        expect(r.version).toBe(1);
        expect(r.embedded).toBe(0);
    });

    it('regression: a re-ingest reuses an unchanged chunk vector by its text, not its hash', async () => {
        const emb = embedder();
        const mem = createKnowledgeMemory({ embedder: emb });
        await mem.ingest({ id: 'd', text: 'stable paragraph one' });
        const before = emb.calls.length;
        const r = await mem.ingest({ id: 'd', text: 'stable paragraph one', metadata: { v: 2 } });
        expect(r.status).toBe('updated');
        expect(r.embedded).toBe(0);
        expect(emb.calls.length).toBe(before);
    });

    it('is on the one TextEmbedder type and reports the dense index kind', async () => {
        const mem = createKnowledgeMemory({ embedder: embedder(), index: 'hnsw' });
        await mem.ingest({ id: 'a', text: 'alpha beta' });
        expect(mem.indexKind()).toBe('hnsw');
        expect((await mem.retrieve('alpha', { topK: 1 }))[0]!.source.sourceId).toBe('a');
    });
});
