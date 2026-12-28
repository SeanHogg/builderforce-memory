// Trusted inputs for @builderforce/agent-tools/node-scan. Keep application imports lazy.
import assert from 'node:assert/strict';

export const startup = {
    name: 'local backend',
    limit: 76,
    async run() {
        const { createLocalMemoryStoreBackend } = await import('../packages/memory-mcp/dist/backends/memory-store.js');
        await createLocalMemoryStoreBackend({ semanticRecall: false });
    },
};

// Insert unrelated IDs on both sides of a fixed prefix, shifting node numbers.
// A sparse upper layer contributes a unique pair. Edges crossing the range must be ignored.
async function sample(mode, padding) {
    const { similarPairSteps } = await import('../packages/memory/dist/retrieval/knowledge-index/pairs.js');
    const ids = Array.from({ length: padding * 2 + 10 }, (_, i) =>
        i < padding ? 'a' + String(i).padStart(6, '0') :
        i < padding + 10 ? 'm' + (i - padding) : 'z' + String(i).padStart(6, '0'));
    const docs = new Map(ids.map(hash => [hash, { hash }]));
    const codes = Array(ids.length).fill(Int8Array.of(1));
    const layers = mode === 'graph' ? [{
        offsets: Uint32Array.from({ length: ids.length + 1 }, (_, i) => i),
        neighbours: Uint32Array.from(ids, (_, i) => (i + 1) % ids.length),
    }, {
        nodes: Uint32Array.of(0, padding, padding + 9, ids.length - 1),
        offsets: Uint32Array.of(0, 1, 2, 3, 4),
        neighbours: Uint32Array.of(padding, padding + 9, padding, padding + 9),
    }] : [];
    const compacted = { mode, ids, hashes: ids, codes, graph: { layers } };
    const expected = [];
    for (let i = 0; i < 10; i++) {
        for (let j = i + 1; j < 10; j++) {
            if (mode === 'exact' || j === i + 1 || (i === 0 && j === 9)) {
                expected.push({ a: 'm' + i, b: 'm' + j, similarity: 1 });
            }
        }
    }
    return {
        run: () => similarPairSteps({ dims: 1, docs, compacted },
            { idPrefix: 'm', minSimilarity: 0, maxPairs: 100 }),
        verify: pairs => assert.deepEqual(pairs, expected),
    };
}

export const queries = ['exact', 'graph'].map(name => ({
    name, small: 100, large: 50_000,
    prepare: padding => sample(name, padding),
}));
