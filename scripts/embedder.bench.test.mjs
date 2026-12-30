import assert from 'node:assert/strict';
import { afterEach, test } from 'node:test';
import { createEndpointEmbedder } from './embedder.bench.mjs';

const realFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = realFetch; });

const embedder = () => createEndpointEmbedder({ baseUrl: 'http://stub/v1/', model: 'm', maxChars: 4 });

test('texts are cut, fetched in batches once, and served from the cache', async () => {
    const batches = [];
    globalThis.fetch = async (url, { body }) => {
        assert.equal(url, 'http://stub/v1/embeddings');
        const { input } = JSON.parse(body);
        batches.push(input.length);
        // Out of order: the index says which text a vector belongs to.
        return Response.json({ data: input.map((text, index) => ({ index, embedding: [text.length, Number(text)] })).reverse() });
    };
    const runtime = embedder();
    const texts = Array.from({ length: 40 }, (_, i) => String(i));
    await runtime.warm([...texts, '12345', '12349']);
    await runtime.warm(texts);
    assert.deepEqual(batches, [32, 9], 'the two long texts are the same after the cut');
    assert.deepEqual([...await runtime.embed('12347')], [4, 1234]);
    assert.equal(runtime.fingerprint, 'm@4chars');
    await assert.rejects(runtime.embed('999'), /not warmed/);
});

test('a refused or short reply throws', async () => {
    globalThis.fetch = async () => new Response('no', { status: 500 });
    await assert.rejects(embedder().warm(['a']), /HTTP 500/);
    globalThis.fetch = async () => Response.json({ data: [] });
    await assert.rejects(embedder().warm(['a']), /0 vectors for 1/);
});
