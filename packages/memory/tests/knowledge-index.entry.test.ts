/**
 * tests/knowledge-index.entry.test.ts — `KnowledgeIndex.entry` (MEM-09): what the index holds of a card, without its text —
 * the stored text hash and the canonical keys — so a host can tell an unchanged card, after a load from disk too.
 */

import { canonicalIndexKeys, createKnowledgeIndex, hashDocText, loadKnowledgeIndex } from '../src/retrieval/knowledge-index/index.js';

const FAST = { m: 8, efConstruction: 48, exactBelow: 0 };

describe('KnowledgeIndex.entry', () => {
    it('returns the stored text hash and the canonical keys (folded, unique, sorted), never the text', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        await index.upsert([{ id: 'src:a.ts', text: 'alpha card', keys: ['  Zeta', 'alphaFn', 'ALPHAFN', ''] }]);
        const entry = index.entry('src:a.ts');
        expect(entry).toEqual({ hash: hashDocText('alpha card'), keys: ['alphafn', 'zeta'] });
        expect(entry!.keys).toEqual(canonicalIndexKeys(['  Zeta', 'alphaFn', 'ALPHAFN', '']));
        expect(Object.keys(entry!).sort()).toEqual(['hash', 'keys']);
    });

    it('returns a given hash as stored, and a card with no keys has none', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        await index.upsert([{ id: 'b', text: 'beta', hash: 'h-beta' }]);
        expect(index.entry('b')).toEqual({ hash: 'h-beta', keys: [] });
    });

    it('regression: an unknown id, and a removed one, answer undefined', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        expect(index.entry('nothing')).toBeUndefined();
        await index.upsert([{ id: 'gone', text: 'gone card' }]);
        index.remove(['gone']);
        expect(index.entry('gone')).toBeUndefined();
    });

    it('follows a keys-only re-upsert (same text hash, new keys)', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        await index.upsert([{ id: 'k', text: 'same text', keys: ['old'] }]);
        await index.upsert([{ id: 'k', text: 'same text', keys: ['new'] }]);
        expect(index.entry('k')).toEqual({ hash: hashDocText('same text'), keys: ['new'] });
    });

    it('regression: survives a serialize → deserialize round-trip', async () => {
        const first = createKnowledgeIndex({ params: FAST });
        await first.upsert([{ id: 'src:a.ts', text: 'alpha card', keys: ['alphaFn'] }, { id: 'src:b.ts', text: 'beta card', hash: 'h-b' }]);
        const loaded = loadKnowledgeIndex(first.serialize());
        for (const id of first.ids()) expect(loaded.entry(id)).toEqual(first.entry(id));
        expect(loaded.entry('src:a.ts')).toEqual({ hash: hashDocText('alpha card'), keys: ['alphafn'] });
        expect(loaded.entry('src:missing.ts')).toBeUndefined();
    });

    it('is a pure read: the digest is unchanged, and mutating the returned keys does not reach the index', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        await index.upsert([{ id: 'p', text: 'pure', keys: ['one'] }]);
        const digest = index.digest();
        const entry = index.entry('p')!;
        (entry.keys as string[]).push('two');
        expect(index.entry('p')!.keys).toEqual(['one']);
        expect(index.digest()).toBe(digest);
        expect((await index.search('two')).map((h) => h.id)).not.toContain('p');
    });
});
