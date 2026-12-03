/**
 * AE-G077 Phase 2: the index lists its doc ids (ids only, never a doc's text), so a host can retire every card under a deleted
 * path, the ones an earlier session persisted included.
 */

import { createKnowledgeIndex, loadKnowledgeIndex } from '../retrieval/knowledge-index/index.js';

const FAST = { m: 8, efConstruction: 48, exactBelow: 0 };
const doc = (id: string) => ({ id, text: `text of ${id}` });

describe('KnowledgeIndex.ids', () => {
    it('regression: lists every id under a prefix, sorted, and all of them with no prefix', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        await index.upsert([doc('src:b.ts'), doc('src:a.ts#intro'), doc('src:a.ts'), doc('src:a.tsx'), doc('sym:x')]);
        expect(index.ids('src:a.ts')).toEqual(['src:a.ts', 'src:a.ts#intro', 'src:a.tsx']);
        expect(index.ids()).toEqual(['src:a.ts', 'src:a.ts#intro', 'src:a.tsx', 'src:b.ts', 'sym:x']);
        expect(index.ids('nothing:')).toEqual([]);
    });

    it('regression: a loaded (persisted) index lists the ids an earlier session upserted, and a removed id is gone', async () => {
        const first = createKnowledgeIndex({ params: FAST });
        await first.upsert([doc('src:gone.md'), doc('src:gone.md#s1'), doc('src:kept.md')]);
        const second = loadKnowledgeIndex(first.serialize());
        expect(second.ids('src:gone.md')).toEqual(['src:gone.md', 'src:gone.md#s1']);
        second.remove(second.ids('src:gone.md'));
        expect(second.ids()).toEqual(['src:kept.md']);
    });

    it('returns ids only: no card text leaves the index', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        await index.upsert([doc('a')]);
        expect(index.ids().every((id) => typeof id === 'string')).toBe(true);
    });
});
