/** tests/entity-arm.test.ts — entities found by shape, and the ranking arm that links facts by them. */

import { entityArm, extractEntities, hybridRetrieve, type RetrievalCandidate } from '../src/retrieval/index.js';

const fact = (id: string, text: string): RetrievalCandidate => ({ id, text });

describe('extractEntities', () => {
    it('finds names, camelCase, joined identifiers and acronyms; drops function words', () => {
        expect(extractEntities("What did Alice's team ship? The HNSW index in recallRanked, see src/memory/types.ts"))
            .toEqual(['alice', 'hnsw', 'recallranked', 'src memory type ts']);
    });

    it('joins a capitalised run, but not across punctuation', () => {
        expect(extractEntities('Met Bob Smith. Paris was cold')).toEqual(['met bob smith', 'paris']);
    });

    it('stays fast on one very long run', () => {
        const start = performance.now();
        extractEntities('a'.repeat(200_000));
        expect(performance.now() - start).toBeLessThan(1_000);
    });
});

describe('entityArm', () => {
    const facts = [
        fact('direct', 'Alice moved to Lisbon'),
        fact('related', 'the Lisbon office closes in June'),
        fact('unrelated', 'the build uses Webpack'),
    ];

    it('matches a lowercase query and follows one shared entity, scoring it lower', () => {
        const hits = entityArm('where is alice', facts);
        expect(hits.map((h) => h.id)).toEqual(['direct', 'related']);
        expect(hits[1]!.score).toBeLessThan(hits[0]!.score);
        expect(entityArm("alice's home", facts)).toEqual(hits);
    });

    it('does not follow an entity that is in too many facts', () => {
        const crowd = Array.from({ length: 20 }, (_, i) => fact(`c${i}`, `note ${i} on Lisbon`));
        expect(entityArm('alice', [facts[0]!, ...crowd]).map((h) => h.id)).toEqual(['direct']);
        expect(entityArm('alice', [facts[0]!, ...crowd.slice(1)])).toHaveLength(20);
    });

    it('uses precomputed entities when given', () => {
        expect(entityArm('zebra', [{ ...facts[2]!, entities: ['zebra'] }]).map((h) => h.id)).toEqual(['unrelated']);
    });
});

describe.each(['weighted', 'rrf'] as const)('entityWeight in %s fusion', (fusion) => {
    const facts = [fact('direct', 'Alice moved to Lisbon'), fact('related', 'the Lisbon office closes'), fact('other', 'Webpack config')];
    const ids = (opts: object) => hybridRetrieve({ text: 'alice' }, facts, { fusion, ...opts }).map((h) => h.id);

    it('is off by default and adds the linked fact when on', () => {
        expect(ids({})).toEqual(['direct']);
        expect(hybridRetrieve({ text: 'alice' }, facts, { fusion, entityWeight: 0 })).toEqual(hybridRetrieve({ text: 'alice' }, facts, { fusion }));
        expect(ids({ entityWeight: 0.2 })).toEqual(['direct', 'related']);
    });

    it('respects the filter and the candidate pool', () => {
        expect(ids({ entityWeight: 0.2, filter: (c: RetrievalCandidate) => c.id !== 'related' })).toEqual(['direct']);
        expect(ids({ entityWeight: 0.2, candidatePool: 1 })).toEqual(['direct']);
    });
});
