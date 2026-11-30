/**
 * src/contract/regression.embeddingFingerprint.test.ts — the one fingerprint policy over the stores that keep vectors.
 *
 * Before it, every store compared fingerprints by its own `===`, a store written with no embedder read as "no vectors"
 * only by accident of an empty string, and nothing said what a legacy fingerprint meant. Each case is pinned by one
 * `regression:` test, and the compatibility cases load stores written the way earlier releases wrote them.
 */

import { createKnowledgeIndex, formatEmbeddingFingerprint, loadKnowledgeIndex, type EmbedderPort } from '../retrieval/knowledge-index/index.js';
import { createKnowledgeMemory } from '../knowledge-memory/knowledgeMemory.js';
import { createMemoryKnowledgePersistence } from '../knowledge-memory/persistence.js';

const FAST = { m: 8, efConstruction: 48, exactBelow: 0 };
const DIMS = 8;

/** A deterministic embedder: one term per axis. */
function embedder(fingerprint: string): EmbedderPort & { calls: number } {
    const port = {
        fingerprint,
        dims: DIMS,
        calls: 0,
        async embed(texts: string[]): Promise<Float32Array[]> {
            port.calls += texts.length;
            return texts.map((text) => {
                const v = new Float32Array(DIMS);
                for (const ch of text) v[ch.charCodeAt(0) % DIMS]! += 1;
                return v;
            });
        },
    };
    return port;
}

const DOCS = [
    { id: 'a', text: 'alpha beta gamma' },
    { id: 'b', text: 'delta epsilon zeta' },
    { id: 'c', text: 'eta theta iota' },
];

const BONSAI = formatEmbeddingFingerprint({ vendor: 'bfi', model: 'bonsai-4b-q1_0', revision: 'r1', dimension: DIMS, pooling: 'last-token', normalised: true });
const LEGACY_BGE = 'Xenova/bge-small-en-v1.5:fp32:cls:0123abcd';

describe('regression: embedding fingerprint policy', () => {
    it('regression: an index stored under a legacy fingerprint loads, serves lexical, and is re-embedded under the canonical one', async () => {
        const old = embedder(LEGACY_BGE);
        const index = createKnowledgeIndex({ embedder: old, params: FAST });
        await index.upsert(DOCS);
        await index.compact();

        const next = embedder(BONSAI);
        const loaded = loadKnowledgeIndex(index.serialize(), next);
        expect(loaded.tiers()).toEqual(['exact', 'lexical']);
        expect(await loaded.search('alpha', { tiers: ['dense'] })).toEqual([]);

        await loaded.compact();
        expect(loaded.tiers()).toEqual(['exact', 'lexical', 'dense']);
        // Every card was embedded again under the new fingerprint — none of the old vectors was reused.
        expect(next.calls).toBe(DOCS.length);
    });

    it('regression: an index stored with NO fingerprint (built with no embedder) loads and is stale until compacted', async () => {
        const bare = createKnowledgeIndex({ params: FAST });
        await bare.upsert(DOCS);
        const bytes = bare.serialize();

        const next = embedder(BONSAI);
        const loaded = loadKnowledgeIndex(bytes, next);
        expect(loaded.size()).toBe(DOCS.length);
        expect(loaded.tiers()).toEqual(['exact', 'lexical']);
        await loaded.compact();
        expect(loaded.tiers()).toEqual(['exact', 'lexical', 'dense']);
    });

    it('regression: the same canonical fingerprint stays dense with no re-embed', async () => {
        const first = embedder(BONSAI);
        const index = createKnowledgeIndex({ embedder: first, params: FAST });
        await index.upsert(DOCS);
        await index.compact();

        const again = embedder(BONSAI);
        const loaded = loadKnowledgeIndex(index.serialize(), again);
        expect(loaded.tiers()).toEqual(['exact', 'lexical', 'dense']);
        await loaded.compact();
        expect(again.calls).toBe(0);
    });

    it('regression: knowledge memory reports a document stored with no fingerprint as stale, never compared', async () => {
        const textEmbedder = { dimensions: DIMS, fingerprint: BONSAI, async embed(text: string) { return (await embedder(BONSAI).embed([text]))[0]!; } };
        const inner = createMemoryKnowledgePersistence();
        const memory = createKnowledgeMemory({ embedder: textEmbedder, persistence: inner });
        await memory.ingest({ id: 'doc', text: 'alpha beta gamma delta' });

        // A store written before fingerprints were recorded: the field is simply absent.
        const legacyDocs = (await inner.load()).map((doc) => ({ ...doc, fingerprint: undefined as unknown as string }));
        const persistence = { ...inner, load: async () => legacyDocs };
        const fresh = createKnowledgeMemory({ embedder: textEmbedder, persistence });
        expect(await fresh.load()).toEqual({ restored: 0, stale: ['doc'] });
    });
});
