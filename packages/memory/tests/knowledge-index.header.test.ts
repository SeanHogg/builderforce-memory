import { createKnowledgeIndex, knowledgeIndexHeader } from '../src/retrieval/knowledge-index/index.js';
import { makeEmbedder } from './knowledge-index.fixture.js';

it('regression: a short header identifies the stored embedding without loading the cards', async () => {
    const embedder = makeEmbedder(16);
    const index = createKnowledgeIndex({ embedder });
    await index.upsert([{ id: 'card', text: 'text '.repeat(100) }]);
    await index.compact();
    const bytes = index.serialize();
    const end = 16 + new TextEncoder().encode(embedder.fingerprint).length;
    const header = bytes.subarray(0, end);
    expect(knowledgeIndexHeader(header)).toMatchObject({ fingerprint: embedder.fingerprint, dims: 16 });
    expect(() => knowledgeIndexHeader(header.subarray(0, end - 1))).toThrow(/truncated/);
    const unsupported = header.slice();
    unsupported[4] = 255;
    expect(() => knowledgeIndexHeader(unsupported)).toThrow(/unsupported version/);
    unsupported[0] = 0;
    expect(() => knowledgeIndexHeader(unsupported)).toThrow(/not a serialized index/);
});
