import {
    EMBEDDER_CHAIN, QWEN3_EMBEDDING, acceptedRevisions, checkRecipe, declaredEmbedderFingerprint,
    embedderChainFor, embedderForHost, engineEmbeddingRevision, hostedEmbedderLink, isFingerprintCurrent,
} from '../src/retrieval/knowledge-index/index.js';

const native = embedderChainFor('agent-runtime')[0]!;
const web = embedderChainFor('browser')[0]!;
const recipe = (revision: string) => ({ revision, pooling: 'last-token', normalised: true });

describe('host-specific engine recipes', () => {
    it('regression: native and web are independent successors to the same historical Bonsai revisions', () => {
        expect(native).toBe(EMBEDDER_CHAIN[0]);
        expect(embedderChainFor('vscode')[0]).toBe(native);
        expect(acceptedRevisions(native)).toEqual(['r1', 'r2', 'r4']);
        expect(acceptedRevisions(web)).toEqual(['r1', 'r2', 'r4-web']);
        expect(embedderForHost(web, 'native')).toEqual(native);
        expect(embedderForHost(native, 'web')).toEqual(web);
        for (const revision of ['r1', 'r2']) {
            expect(declaredEmbedderFingerprint(native, 2560, revision)).toBe(declaredEmbedderFingerprint(web, 2560, revision));
        }
        const r2 = declaredEmbedderFingerprint(native, 2560, 'r2');
        const r4 = declaredEmbedderFingerprint(native, 2560, 'r4');
        const browser = declaredEmbedderFingerprint(web, 2560, 'r4-web');
        expect(isFingerprintCurrent(r4, r2)).toBe(false);
        expect(isFingerprintCurrent(browser, r2)).toBe(false);
        expect(isFingerprintCurrent(r4, browser)).toBe(false);
    });

    it('regression: a host cannot label answers with the other host’s revision, even if supplied explicitly', () => {
        for (const [link, own, other] of [[native, 'r4', 'r4-web'], [web, 'r4-web', 'r4']] as const) {
            expect(engineEmbeddingRevision({ embedding: recipe(own) }, link)).toBe(own);
            expect(() => checkRecipe(link, recipe(own), own)).not.toThrow();
            expect(() => checkRecipe(link, recipe('r2'), own)).toThrow(/changed its recipe/);
            expect(() => checkRecipe(link, recipe(other), other)).toThrow();
            expect(() => engineEmbeddingRevision({ embedding: recipe(other) }, link)).toThrow();
            expect(() => declaredEmbedderFingerprint(link, 2560, other)).toThrow(/is not accepted/);
        }
    });

    it('regression: Qwen requires its own entry and each host keeps its r3 identity', () => {
        const key = 'qwen3-embedding-0.6b';
        const qwenWeb = embedderForHost(QWEN3_EMBEDDING, 'web');
        for (const [link, own, other] of [[QWEN3_EMBEDDING, 'r3', 'r3-web'], [qwenWeb, 'r3-web', 'r3']] as const) {
            const support = { embedding: recipe('r4'), embeddingModels: { [key]: recipe(own) } };
            expect(engineEmbeddingRevision(support, link)).toBe(own);
            expect(() => engineEmbeddingRevision({ embedding: recipe(own) }, link)).toThrow(/does not state/);
            expect(() => engineEmbeddingRevision({ embeddingModels: Object.create(support.embeddingModels) }, link)).toThrow(/does not state/);
            expect(() => engineEmbeddingRevision({ embeddingModels: { [key]: recipe(other) } }, link)).toThrow();
            expect(declaredEmbedderFingerprint(link, 1024, own)).toContain(`|${own}|`);
            expect(() => declaredEmbedderFingerprint(link, 1024, 'r4')).toThrow();
        }
    });

    it('regression: distinguish unknown support, legacy r1 and malformed records', () => {
        expect(engineEmbeddingRevision(null, native)).toBeUndefined();
        expect(engineEmbeddingRevision(undefined, native)).toBeUndefined();
        expect(engineEmbeddingRevision({}, native)).toBe('r1');
        expect(() => engineEmbeddingRevision({}, QWEN3_EMBEDDING)).toThrow(/does not state/);
        for (const support of [{ embedding: null }, { embeddingModels: {} }, { embedding: { revision: 4 } }]) {
            expect(() => engineEmbeddingRevision(support, native)).toThrow(/no readable embedding recipe/);
        }
        expect(() => checkRecipe(native, { ...recipe('r4'), pooling: 'mean' })).toThrow();
        expect(() => checkRecipe(native, { ...recipe('r4'), normalised: false })).toThrow();
    });

    it('regression: preserve hosted providers and allow only the declared revision without a history', () => {
        const hosted = hostedEmbedderLink('openai', 'my-model');
        expect(embedderForHost(hosted, 'web')).toBe(hosted);
        expect(acceptedRevisions(hosted)).toEqual([hosted.revision]);
        const legacy = { ...native, acceptedRevisions: undefined };
        expect(engineEmbeddingRevision({ embedding: recipe('r1') }, legacy)).toBe('r1');
        expect(() => engineEmbeddingRevision({ embedding: recipe('r4') }, legacy)).toThrow();
    });
});
