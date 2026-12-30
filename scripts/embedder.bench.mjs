// Embeddings from an OpenAI-compatible `/embeddings` endpoint, for the recall benchmark.
const BATCH = 32;

/**
 * An embedder in the shape `recallRanked` accepts. `warm` fetches in batches and caches by text, so ranking
 * makes no request; `embed` therefore refuses a text that was not warmed. Texts are cut to `maxChars`,
 * which is part of the fingerprint because it changes the vectors.
 */
export function createEndpointEmbedder({ baseUrl, model, maxChars }) {
    const vectors = new Map();
    const url = `${baseUrl.replace(/\/$/, '')}/embeddings`;

    async function fetchBatch(input) {
        const response = await fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model, input }),
        });
        if (!response.ok) throw new Error(`Embedding failed: HTTP ${response.status} from ${url}`);
        const { data } = await response.json();
        if (data?.length !== input.length) throw new Error(`Embedding returned ${data?.length ?? 0} vectors for ${input.length} texts`);
        for (const { index, embedding } of data) vectors.set(input[index], Float32Array.from(embedding));
    }

    const cut = text => text.slice(0, maxChars);
    return {
        fingerprint: `${model}@${maxChars}chars`,
        async embed(text) {
            const vector = vectors.get(cut(text));
            if (!vector) throw new Error('Text was not warmed');
            return vector;
        },
        async warm(texts) {
            const missing = [...new Set(texts.map(cut))].filter(text => !vectors.has(text));
            // One batch at a time: a local model server answers them one by one anyway.
            for (let i = 0; i < missing.length; i += BATCH) await fetchBatch(missing.slice(i, i + BATCH));
        },
    };
}
