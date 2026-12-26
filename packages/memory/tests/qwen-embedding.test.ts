/**
 * tests/qwen-embedding.test.ts — Qwen3-Embedding 0.6B as a declared link that is not the default, and the fusion values a
 * link may bring to a search.
 */

import {
    EMBEDDER_CHAIN, QWEN3_EMBEDDING, createKnowledgeIndex, declaredEmbedderFingerprint, embedderChainFor, isFingerprintCurrent,
    type DenseRanking, type EmbedderPort,
} from '../src/retrieval/knowledge-index/index.js';

describe('the Qwen3-Embedding link', () => {
    it('declares the values the engine answered with', () => {
        expect(QWEN3_EMBEDDING).toEqual({
            id: 'qwen3-embedding',
            engine: 'bfi',
            vendor: 'bfi',
            model: 'qwen3-embedding-0.6b-q8_0',
            engineKey: 'qwen3-embedding-0.6b',
            revision: 'r3',
            acceptedRevisions: ['r3'],
            pooling: 'last-token',
            normalised: true,
            dimension: 1024,
            ranking: { rrfK: 10, vectorWeight: 3 },
            surfaces: ['vscode', 'agent-runtime'],
        });
    });

    it('is not the default: Bonsai is, on every surface that runs bfi', () => {
        expect(EMBEDDER_CHAIN.map((link) => link.model)).toEqual(['bonsai-4b-q1_0', '@cf/baai/bge-m3']);
        for (const surface of ['vscode', 'agent-runtime', 'browser'] as const) expect(embedderChainFor(surface)[0]!.id).toBe('bonsai');
        expect(EMBEDDER_CHAIN[0]!.engineKey).toBeUndefined();
        expect(EMBEDDER_CHAIN[0]!.ranking).toBeUndefined();
    });

    it('labels r3 vectors only, at the declared width, and never like Bonsai\'s', () => {
        const label = declaredEmbedderFingerprint(QWEN3_EMBEDDING, 1024, 'r3');
        expect(label).toBe('emb1|bfi|qwen3-embedding-0.6b-q8_0|r3|1024|last-token|l2');
        for (const revision of ['r1', 'r2']) expect(() => declaredEmbedderFingerprint(QWEN3_EMBEDDING, 1024, revision)).toThrow(/is not accepted \(r3\)/);
        expect(() => declaredEmbedderFingerprint(QWEN3_EMBEDDING, 2560)).toThrow(/declared 1024/);
        expect(isFingerprintCurrent(declaredEmbedderFingerprint(EMBEDDER_CHAIN[0]!, 1024), label)).toBe(false);
    });
});

describe('the fusion values of a link', () => {
    /** `words` is first by text and second by vector; `meaning` the other way round. */
    const DOCS = [
        { id: 'a-words', text: 'lease lease lease end' },
        { id: 'b-meaning', text: 'lease rental agreement' },
        { id: 'c-other', text: 'unrelated card' },
    ];
    const VECTORS: Record<string, number[]> = { 'lease lease lease end': [0.8, 0.6], 'lease rental agreement': [1, 0], 'unrelated card': [0, 1], lease: [1, 0] };
    const port = (ranking?: DenseRanking): EmbedderPort => ({
        fingerprint: 'two-wide', dims: 2, ...(ranking ? { ranking } : {}),
        embed: async (texts) => texts.map((text) => Float32Array.from(VECTORS[text]!)),
    });
    async function search(ranking?: DenseRanking, tiers?: Array<'exact' | 'lexical' | 'dense'>, rrfK?: number) {
        const index = createKnowledgeIndex({ embedder: port(ranking), ...(rrfK ? { params: { rrfK } } : {}) });
        await index.upsert(DOCS);
        await index.compact();
        return { digest: index.digest(), hits: await index.search('lease', { k: 3, ...(tiers ? { tiers } : {}) }) };
    }

    it('regression: exact keys stay ahead of even a high-weight vector hit', async () => {
        const index = createKnowledgeIndex({ embedder: port({ rrfK: 1, vectorWeight: 3 }) });
        await index.upsert([...DOCS.slice(0, 2), { ...DOCS[2]!, keys: ['lease'] }]);
        await index.compact();
        expect((await index.search('lease', { k: 2 }))[0]).toMatchObject({ id: 'c-other', tier: 'exact' });
    });

    it('without any (Bonsai) the index\'s own K of 60 and equal weights hold', async () => {
        const { hits } = await search(EMBEDDER_CHAIN[0]!.ranking);
        expect(hits.map((h) => [h.id, h.score])).toEqual([
            ['a-words', 1 / 61 + 1 / 62], ['b-meaning', 1 / 62 + 1 / 61], ['c-other', 1 / 63],
        ]);
        expect((await search(undefined, undefined, 20)).hits[0]!.score).toBe(1 / 21 + 1 / 22);
    });

    it('regression: a link\'s own values rank its vectors, and leave the index\'s bytes alone', async () => {
        const { hits, digest } = await search(QWEN3_EMBEDDING.ranking);
        expect(hits.map((h) => h.id)).toEqual(['b-meaning', 'a-words', 'c-other']);
        expect(hits[0]!.score).toBeCloseTo(1 / 12 + 3 / 11, 12);
        expect(hits[1]!.score).toBeCloseTo(1 / 11 + 3 / 12, 12);
        expect(digest).toBe((await search()).digest);
    });

    it('a search its vectors take no part in is ranked by the index\'s own values', async () => {
        expect((await search(QWEN3_EMBEDDING.ranking, ['lexical'])).hits).toEqual((await search(undefined, ['lexical'])).hits);
    });
});
