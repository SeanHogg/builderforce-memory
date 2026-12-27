/**
 * tests/embedding-fingerprint.test.ts — the ONE embedding-fingerprint policy and the declared
 * embedder chain: the string format, the stale rule, and the chain as data.
 */

import {
    EMBEDDER_CHAIN,
    EMBEDDING_FINGERPRINT_TAG,
    HOSTED_EMBEDDER_PROVIDERS,
    declaredEmbedderFingerprint,
    embedderChainFor,
    hostedEmbedderLink,
    hostedEmbedderModel,
    fingerprintStatus,
    formatEmbeddingFingerprint,
    isFingerprintCurrent,
    parseEmbeddingFingerprint,
    type EmbeddingFingerprint,
} from '../src/retrieval/knowledge-index/index.js';

const BONSAI_2560: EmbeddingFingerprint = {
    vendor: 'bfi',
    model: 'bonsai-4b-q1_0',
    revision: 'r1',
    dimension: 2560,
    pooling: 'last-token',
    normalised: true,
};

describe('formatEmbeddingFingerprint / parseEmbeddingFingerprint', () => {
    it('writes the canonical string and reads it back', () => {
        const text = formatEmbeddingFingerprint(BONSAI_2560);
        expect(text).toBe('emb1|bfi|bonsai-4b-q1_0|r1|2560|last-token|l2');
        expect(text.startsWith(EMBEDDING_FINGERPRINT_TAG)).toBe(true);
        expect(parseEmbeddingFingerprint(text)).toEqual(BONSAI_2560);
    });

    it('keeps a vendor model id with "@" and "/" whole', () => {
        const fp: EmbeddingFingerprint = { vendor: 'cloudflare', model: '@cf/baai/bge-m3', revision: 'r1', dimension: 1024, pooling: 'vendor', normalised: false };
        expect(parseEmbeddingFingerprint(formatEmbeddingFingerprint(fp))).toEqual(fp);
    });

    it('refuses a field that would break the format, never guessing', () => {
        expect(() => formatEmbeddingFingerprint({ ...BONSAI_2560, model: 'a|b' })).toThrow(/model/);
        expect(() => formatEmbeddingFingerprint({ ...BONSAI_2560, vendor: '' })).toThrow(/vendor/);
        expect(() => formatEmbeddingFingerprint({ ...BONSAI_2560, dimension: 0 })).toThrow(/dimension/);
        expect(() => formatEmbeddingFingerprint({ ...BONSAI_2560, dimension: 2.5 })).toThrow(/dimension/);
        expect(() => formatEmbeddingFingerprint({ ...BONSAI_2560, pooling: 'max' as never })).toThrow(/pooling/);
    });

    it('reads nothing from a legacy or malformed string', () => {
        for (const text of ['', 'fake/64', 'Xenova/bge-small-en-v1.5:fp32:cls:abc', 'emb1|bfi|m|r1|0|cls|l2', 'emb1|bfi|m|r1|8|cls|zip', 'emb2|bfi|m|r1|8|cls|l2', 'emb1|bfi|m|r1|8|cls']) {
            expect(parseEmbeddingFingerprint(text)).toBeUndefined();
        }
        expect(parseEmbeddingFingerprint(undefined)).toBeUndefined();
        expect(parseEmbeddingFingerprint(null)).toBeUndefined();
    });
});

describe('fingerprintStatus', () => {
    const current = formatEmbeddingFingerprint(BONSAI_2560);

    it('is current only for the same fingerprint', () => {
        expect(fingerprintStatus(current, current)).toBe('current');
        expect(isFingerprintCurrent(current, current)).toBe(true);
        // A host's own non-canonical id is still compared by equality.
        expect(fingerprintStatus('fake/64', 'fake/64')).toBe('current');
    });

    it('reads a store with no fingerprint as stale', () => {
        for (const stored of [undefined, null, '']) {
            expect(fingerprintStatus(stored, current)).toBe('missing');
            expect(isFingerprintCurrent(stored, current)).toBe(false);
        }
        expect(fingerprintStatus(current, '')).toBe('missing');
    });

    it('tells a legacy fingerprint from a changed canonical one — both stale', () => {
        expect(fingerprintStatus('fastembed/bge-small-en-v1.5', current)).toBe('legacy');
        const other = formatEmbeddingFingerprint({ ...BONSAI_2560, revision: 'r2' });
        expect(fingerprintStatus(other, current)).toBe('changed');
        expect(isFingerprintCurrent(other, current)).toBe(false);
        // The same model at another width is another fingerprint.
        expect(isFingerprintCurrent(formatEmbeddingFingerprint({ ...BONSAI_2560, dimension: 1024 }), current)).toBe(false);
    });
});

describe('the declared embedder chain', () => {
    it('defaults to Bonsai 4B, with the cloud failover declared after it', () => {
        expect(EMBEDDER_CHAIN.map((link) => link.id)).toEqual(['bonsai', 'cloud-failover']);
        expect(EMBEDDER_CHAIN[0]).toMatchObject({ engine: 'bfi', model: 'bonsai-4b-q1_0', pooling: 'last-token', normalised: true });
        expect(EMBEDDER_CHAIN[1]).toMatchObject({ engine: 'workers-ai', vendor: 'cloudflare', dimension: 1024 });
    });

    it('gives each surface its links in order', () => {
        expect(embedderChainFor('vscode').map((link) => link.id)).toEqual(['bonsai']);
        expect(embedderChainFor('agent-runtime').map((link) => link.id)).toEqual(['bonsai']);
        expect(embedderChainFor('browser').map((link) => link.id)).toEqual(['bonsai']);
        expect(embedderChainFor('api').map((link) => link.id)).toEqual(['cloud-failover']);
    });

    it('fingerprints Bonsai at its MEASURED width and the failover at its declared one', () => {
        const [bonsai, failover] = EMBEDDER_CHAIN as readonly [typeof EMBEDDER_CHAIN[0], typeof EMBEDDER_CHAIN[0]];
        expect(declaredEmbedderFingerprint(bonsai, 2560)).toBe('emb1|bfi|bonsai-4b-q1_0|r1|2560|last-token|l2');
        expect(declaredEmbedderFingerprint(failover)).toBe('emb1|cloudflare|@cf/baai/bge-m3|r1|1024|vendor|raw');
        expect(() => declaredEmbedderFingerprint(bonsai)).toThrow(/no dimension/);
        expect(() => declaredEmbedderFingerprint(failover, 768)).toThrow(/declared 1024/);
    });

    it('regression: Bonsai accepts r1, r2 and native r4, oldest first, while its declared revision stays r1 for installed readers', () => {
        const [bonsai, failover] = EMBEDDER_CHAIN as readonly [typeof EMBEDDER_CHAIN[0], typeof EMBEDDER_CHAIN[0]];
        expect(bonsai!.revision).toBe('r1');
        expect(bonsai!.acceptedRevisions).toEqual(['r1', 'r2', 'r4']);
        expect(failover!.acceptedRevisions).toBeUndefined();
        // A host labels vectors with the revision the engine reported: another label, so the two are never compared.
        const r2 = declaredEmbedderFingerprint(bonsai!, 2560, 'r2');
        expect(r2).toBe('emb1|bfi|bonsai-4b-q1_0|r2|2560|last-token|l2');
        // The form a host uses that must also run on a package from before the argument.
        expect(declaredEmbedderFingerprint({ ...bonsai!, revision: 'r2' }, 2560)).toBe(r2);
        expect(declaredEmbedderFingerprint(bonsai!, 2560, 'r1')).toBe(declaredEmbedderFingerprint(bonsai!, 2560));
        expect(isFingerprintCurrent(declaredEmbedderFingerprint(bonsai!, 2560), r2)).toBe(false);
    });

    it('regression: refuses to label vectors with a revision the link does not accept', () => {
        const [bonsai, failover] = EMBEDDER_CHAIN as readonly [typeof EMBEDDER_CHAIN[0], typeof EMBEDDER_CHAIN[0]];
        expect(() => declaredEmbedderFingerprint(bonsai!, 2560, 'r3')).toThrow(/r3 is not accepted \(r1, r2, r4\)/);
        expect(() => declaredEmbedderFingerprint(failover!, undefined, 'r2')).toThrow(/r2 is not accepted \(r1\)/);
    });

    it('never gives the two links one fingerprint, so their vectors cannot be mixed', () => {
        const [bonsai, failover] = EMBEDDER_CHAIN as readonly [typeof EMBEDDER_CHAIN[0], typeof EMBEDDER_CHAIN[0]];
        expect(isFingerprintCurrent(declaredEmbedderFingerprint(bonsai, 1024), declaredEmbedderFingerprint(failover))).toBe(false);
    });
});

describe('a user-configured hosted provider is chain data', () => {
    it('names the provider default and strips config prefixes', () => {
        expect(hostedEmbedderModel('openai', '')).toBe('text-embedding-3-small');
        expect(hostedEmbedderModel('openai', ' openai/text-embedding-3-large ')).toBe('text-embedding-3-large');
        expect(hostedEmbedderModel('gemini', 'models/gemini/gemini-embedding-001')).toBe('gemini-embedding-001');
        expect(hostedEmbedderModel('voyage', 'voyage/voyage-code-3')).toBe('voyage-code-3');
        expect(hostedEmbedderModel('voyage', undefined)).toBe('voyage-4-large');
        expect(HOSTED_EMBEDDER_PROVIDERS.voyage.maxInputTokens['voyage-3']).toBe(32000);
    });

    it('carries its own fingerprint at the width the API answered, never Bonsai\'s', () => {
        const link = hostedEmbedderLink('openai', 'text-embedding-3-small');
        expect(link).toMatchObject({ id: 'hosted-openai', engine: 'hosted-api', vendor: 'openai' });
        expect(declaredEmbedderFingerprint(link, 1536)).toBe('emb1|openai|text-embedding-3-small|r1|1536|vendor|raw');
        expect(isFingerprintCurrent(declaredEmbedderFingerprint(EMBEDDER_CHAIN[0]!, 1536), declaredEmbedderFingerprint(link, 1536))).toBe(false);
    });

    it('regression: it is never part of the default chain, so no surface runs a hosted API unasked', () => {
        expect(EMBEDDER_CHAIN.some((l) => l.engine === 'hosted-api')).toBe(false);
        expect(embedderChainFor('agent-runtime').map((l) => l.id)).toEqual(['bonsai']);
    });
});
