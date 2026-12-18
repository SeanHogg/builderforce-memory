/**
 * tests/knowledge-index.journal.test.ts — `KnowledgeIndex.journal` / `restore` (MEM-09): an undo record of only the touched
 * cards, so a host rolls back a failed commit without copying the index.
 */

import { jest } from '@jest/globals';
import { createKnowledgeIndex, loadKnowledgeIndex, type EmbedderPort } from '../src/retrieval/knowledge-index/index.js';
import { EMBED_BATCH } from '../src/retrieval/knowledge-index/embeddings.js';

const FAST = { m: 8, efConstruction: 48, exactBelow: 0 };
const QUERIES = ['alpha', 'beta card', 'gamma', 'alphafn', 'newkey', 'delta'];

/** Character-bucket vectors: deterministic, so the dense tier answers the same before and after a restore. */
function bucketEmbedder(dims = 16): EmbedderPort {
    return {
        fingerprint: 'bucket-v1', dims,
        async embed(texts: string[]) {
            return texts.map((t) => {
                const v = new Float32Array(dims);
                for (const ch of t.toLowerCase()) {
                    const i = ch.charCodeAt(0) % dims;
                    v[i] = (v[i] ?? 0) + 1;
                }
                return v;
            });
        },
    };
}

async function seeded(embedder?: EmbedderPort) {
    const index = createKnowledgeIndex({ params: FAST, ...(embedder ? { embedder } : {}) });
    await index.upsert([
        { id: 'a', text: 'alpha card', keys: ['alphaFn'] },
        { id: 'b', text: 'beta card' },
        { id: 'c', text: 'gamma card', keys: ['gammaFn'] },
    ]);
    return index;
}

async function stateOf(index: Awaited<ReturnType<typeof seeded>>) {
    const searches = [];
    for (const q of QUERIES) searches.push(await index.search(q));
    return { digest: index.digest(), size: index.size(), ids: index.ids(), entries: index.ids().map((id) => index.entry(id)), searches };
}

describe('KnowledgeIndex.journal / restore', () => {
    it('regression: undoes a changed card, a keys-only change, a new card and a removal of the journaled ids — digest, entries and searches as before', async () => {
        // Compacted first: the restore must also leave the compacted snapshot's view (digest covers it) as it was.
        const index = await seeded(bucketEmbedder());
        await index.compact();
        const before = await stateOf(index);

        const journal = index.journal(['a', 'b', 'c', 'd']);
        expect([...journal.ids]).toEqual(['a', 'b', 'c', 'd']);
        await index.upsert([
            { id: 'a', text: 'alpha card rewritten' },
            { id: 'c', text: 'gamma card', keys: ['newKey'] },
            { id: 'd', text: 'delta card' },
        ]);
        index.remove(['b']);
        expect(index.digest()).not.toBe(before.digest);

        index.restore(journal);
        expect(await stateOf(index)).toEqual(before);
    });

    it('restores the dense tier too: a card\'s vector comes back with it', async () => {
        const embedder = bucketEmbedder();
        const index = await seeded(embedder);
        const before = await stateOf(index);
        const journal = index.journal(['a', 'd']);
        await index.upsert([{ id: 'a', text: 'something else entirely' }, { id: 'd', text: 'delta card' }]);
        index.restore(journal);
        expect(await stateOf(index)).toEqual(before);
        expect(index.tiers()).toContain('dense');
    });

    it('leaves ids it did not journal alone, and journals each id once', async () => {
        const index = await seeded();
        const a = index.entry('a');
        const b = index.entry('b');
        const journal = index.journal(['a', 'a']);
        expect([...journal.ids]).toEqual(['a']);
        await index.upsert([{ id: 'a', text: 'changed' }, { id: 'b', text: 'beta changed' }]);
        index.restore(journal);
        expect(index.entry('a')).toEqual(a);
        expect(index.entry('b')!.hash).not.toBe(b!.hash);
    });

    it('works on a loaded index, and an empty journal restores nothing', async () => {
        const loaded = loadKnowledgeIndex((await seeded()).serialize());
        const before = await stateOf(loaded);
        const journal = loaded.journal(['b']);
        loaded.remove(['b']);
        loaded.restore(journal);
        loaded.restore(loaded.journal([]));
        expect(await stateOf(loaded)).toEqual(before);
    });

    it('regression: a journal from another index is refused', async () => {
        const one = await seeded();
        const other = await seeded();
        expect(() => other.restore(one.journal(['a']))).toThrow(/did not take/);
    });

    it('regression: serialize() after a restore is byte-identical to before the journaled writes', async () => {
        const index = await seeded(bucketEmbedder());
        const before = index.serialize();
        const journal = index.journal(['a', 'b', 'c', 'd']);
        await index.upsert([{ id: 'a', text: 'alpha card rewritten' }, { id: 'c', text: 'gamma card', keys: ['newKey'] }, { id: 'd', text: 'delta' }]);
        index.remove(['b']);
        expect(index.serialize()).not.toEqual(before);
        index.restore(journal);
        expect(index.serialize()).toEqual(before);
    });

    it('regression: an id both upserted and removed in one journal window comes back as it was', async () => {
        const index = await seeded(bucketEmbedder());
        const before = await stateOf(index);
        const bytes = index.serialize();
        const journal = index.journal(['a', 'd']);
        await index.upsert([{ id: 'a', text: 'alpha card rewritten', keys: ['otherKey'] }, { id: 'd', text: 'delta card' }]);
        index.remove(['a', 'd']);
        index.restore(journal);
        expect(await stateOf(index)).toEqual(before);
        expect(index.serialize()).toEqual(bytes);
    });

    it('regression: undoes an upsert whose embedder threw after some slices, a remove and a keys change on a pending card', async () => {
        const inner = bucketEmbedder();
        let calls = 0;
        const embed = jest.fn(async (texts: string[]) => {
            calls += 1;
            // Call 1 seeds; call 2 is the failing upsert's first slice; call 3, its second slice, throws.
            if (calls === 3) throw new Error('embedder down');
            return inner.embed(texts);
        });
        const index = await seeded({ fingerprint: inner.fingerprint, dims: inner.dims, embed });
        const digest = index.digest();
        const bytes = index.serialize();

        const fresh = Array.from({ length: EMBED_BATCH + 10 }, (_, i) => ({ id: `n${String(i).padStart(4, '0')}`, text: `new card ${i}` }));
        const journal = index.journal(['a', 'b', 'c', ...fresh.map((d) => d.id)]);
        await expect(index.upsert([...fresh, { id: 'a', text: 'alpha card rewritten' }])).rejects.toThrow(/embedder down/);
        expect(embed).toHaveBeenCalledTimes(3);
        index.remove(['b']);
        // "c" is still pending (never compacted): same text, new keys.
        await index.upsert([{ id: 'c', text: 'gamma card', keys: ['otherKey'] }]);
        expect(index.digest()).not.toBe(digest);

        index.restore(journal);
        expect(index.digest()).toBe(digest);
        expect(index.serialize()).toEqual(bytes);
    });

    it('regression: a restore across a compact() after an upsert is refused and changes nothing', async () => {
        const index = await seeded(bucketEmbedder());
        const journal = index.journal(['a', 'd']);
        await index.upsert([{ id: 'a', text: 'alpha card rewritten' }, { id: 'd', text: 'delta card' }]);
        await index.compact();
        const digest = index.digest();
        const bytes = index.serialize();
        expect(() => index.restore(journal)).toThrow(/compact\(\) ran after this journal was taken/);
        expect(index.digest()).toBe(digest);
        expect(index.serialize()).toEqual(bytes);
    });

    it('regression: a restore across a compact() after a remove is refused and changes nothing', async () => {
        const index = await seeded(bucketEmbedder());
        await index.compact();
        const journal = index.journal(['b']);
        index.remove(['b']);
        await index.compact();
        const digest = index.digest();
        const bytes = index.serialize();
        expect(() => index.restore(journal)).toThrow(/compact\(\) ran after this journal was taken/);
        expect(index.digest()).toBe(digest);
        expect(index.serialize()).toEqual(bytes);
        expect(index.entry('b')).toBeUndefined();
    });
});
