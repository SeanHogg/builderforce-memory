/**
 * tests/knowledge-index.chunkRecord.test.ts — code chunk records in the knowledge index: the id and doc
 * shape, the round trip through serialize/load, and the compatibility with an index that holds cards only.
 */

import {
    chunkRecordBody,
    chunkRecordDoc,
    chunkRecordDocs,
    chunkRecordId,
    createKnowledgeIndex,
    loadKnowledgeIndex,
    parseChunkRecordId,
} from '../src/retrieval/knowledge-index/index.js';
import { makeDocs } from './knowledge-index.fixture.js';

const FAST = { m: 8, efConstruction: 48, exactBelow: 0 };

const LINES = [
    'import { lookup } from "./lookup";',
    '',
    'export function resolveMembership(userId: string) {',
    '  return lookup(userId);',
    '}',
    '',
    'export class PlanLimits {',
    '  max = 3;',
    '}',
];

const FILE = { path: 'api/src/auth/membership.ts', hash: 'h1', lines: LINES };

describe('chunk record ids', () => {
    it('round-trips a ref, with and without a symbol', () => {
        const withSymbol = { path: 'a/b.ts', hash: 'abc', startLine: 3, endLine: 5, symbol: 'resolveMembership' };
        expect(parseChunkRecordId(chunkRecordId(withSymbol))).toEqual(withSymbol);
        const bare = { path: 'a/b.ts', hash: 'abc', startLine: 1, endLine: 60 };
        expect(parseChunkRecordId(chunkRecordId(bare))).toEqual(bare);
    });

    it('is a JSON array of path, hash, start, end, symbol (the shape existing code indexes already carry)', () => {
        expect(chunkRecordId({ path: 'a.ts', hash: 'h', startLine: 2, endLine: 4, symbol: 'f' })).toBe('["a.ts","h",2,4,"f"]');
        expect(chunkRecordId({ path: 'a.ts', hash: 'h', startLine: 2, endLine: 4 })).toBe('["a.ts","h",2,4,""]');
    });

    it('does not mistake a card id, or a malformed array, for a chunk', () => {
        expect(parseChunkRecordId('src:api/src/auth/membership.ts')).toBeUndefined();
        expect(parseChunkRecordId('[not json')).toBeUndefined();
        expect(parseChunkRecordId('["a.ts","h",2]')).toBeUndefined();
        expect(parseChunkRecordId('["a.ts","h","2",4,""]')).toBeUndefined();
        expect(parseChunkRecordId('["a.ts",1,2,4,""]')).toBeUndefined();
    });
});

describe('chunk record docs', () => {
    it('cuts the body from the file lines, 1-based and inclusive', () => {
        expect(chunkRecordBody(LINES, { startLine: 3, endLine: 5 })).toBe(
            'export function resolveMembership(userId: string) {\n  return lookup(userId);\n}',
        );
    });

    it('leads the text with the path and the symbol, and keys the path, its basename and the symbol', () => {
        const [doc] = chunkRecordDocs(FILE, [{ startLine: 3, endLine: 5, symbol: 'resolveMembership' }]);
        expect(doc!.text.startsWith('api/src/auth/membership.ts\nresolveMembership\nexport function')).toBe(true);
        expect(doc!.keys).toEqual(['api/src/auth/membership.ts', 'membership.ts', 'resolveMembership']);
        expect(parseChunkRecordId(doc!.id)).toMatchObject({ path: FILE.path, hash: 'h1', startLine: 3, endLine: 5, symbol: 'resolveMembership' });
    });

    it('a symbol-less chunk has an empty symbol line and only the file keys', () => {
        const doc = chunkRecordDoc({ path: 'README.md', hash: 'h', startLine: 1, endLine: 2, body: 'hello' });
        expect(doc.text).toBe('README.md\n\nhello');
        expect(doc.keys).toEqual(['README.md', 'README.md']);
    });
});

describe('chunk records in an index', () => {
    it('are found by what the body says, and by the exact symbol', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        await index.upsert(chunkRecordDocs(FILE, [
            { startLine: 3, endLine: 5, symbol: 'resolveMembership' },
            { startLine: 7, endLine: 9, symbol: 'PlanLimits' },
        ]));
        const byBody = await index.search('lookup userId', { k: 5, tiers: ['lexical'] });
        expect(byBody.length).toBeGreaterThan(0);
        expect(parseChunkRecordId(byBody[0]!.id)?.symbol).toBe('resolveMembership');
        const bySymbol = await index.search('PlanLimits', { k: 5, tiers: ['exact'] });
        expect(parseChunkRecordId(bySymbol[0]!.id)?.symbol).toBe('PlanLimits');
    });

    it('survive serialize and load with their ids and the same digest', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        const docs = chunkRecordDocs(FILE, [{ startLine: 3, endLine: 5, symbol: 'resolveMembership' }]);
        await index.upsert(docs);
        await index.compact();
        const loaded = loadKnowledgeIndex(index.serialize());
        expect(loaded.digest()).toBe(index.digest());
        expect(loaded.has(docs[0]!.id)).toBe(true);
    });

    it('a changed file hash retires its chunks: the old id is not the new id', () => {
        const before = chunkRecordDocs({ ...FILE, hash: 'h1' }, [{ startLine: 3, endLine: 5, symbol: 'resolveMembership' }]);
        const after = chunkRecordDocs({ ...FILE, hash: 'h2' }, [{ startLine: 3, endLine: 5, symbol: 'resolveMembership' }]);
        expect(after[0]!.id).not.toBe(before[0]!.id);
    });
});

describe('compatibility: an index without chunk records', () => {
    it('an index serialized with cards only still loads and searches, and chunk records can be added to it', async () => {
        const cards = createKnowledgeIndex({ params: FAST });
        await cards.upsert(makeDocs(40));
        await cards.compact();
        const bytes = cards.serialize();
        const digest = cards.digest();

        const loaded = loadKnowledgeIndex(bytes);
        expect(loaded.digest()).toBe(digest);
        expect(loaded.size()).toBe(40);
        expect((await loaded.search('term1', { k: 3 })).length).toBeGreaterThan(0);

        const docs = chunkRecordDocs(FILE, [{ startLine: 3, endLine: 5, symbol: 'resolveMembership' }]);
        await loaded.upsert(docs);
        expect(loaded.size()).toBe(41);
        const hit = (await loaded.search('resolveMembership', { k: 3, tiers: ['exact'] }))[0];
        expect(hit?.id).toBe(docs[0]!.id);

        // Dropping the chunk records gives back the card-only index exactly.
        loaded.remove(docs.map((d) => d.id));
        expect(loaded.digest()).toBe(digest);
    });

    it('regression: a card id is never parsed as a chunk, so a mixed index can be told apart by id', async () => {
        const index = createKnowledgeIndex({ params: FAST });
        const cards = makeDocs(5);
        await index.upsert([...cards, ...chunkRecordDocs(FILE, [{ startLine: 3, endLine: 5, symbol: 'resolveMembership' }])]);
        const ids = (await index.search('resolveMembership term1', { k: 20, tiers: ['exact', 'lexical'] })).map((h) => h.id);
        const chunks = ids.filter((id) => parseChunkRecordId(id));
        const rest = ids.filter((id) => !parseChunkRecordId(id));
        expect(chunks.length).toBe(1);
        expect(rest.every((id) => cards.some((c) => c.id === id))).toBe(true);
    });
});
