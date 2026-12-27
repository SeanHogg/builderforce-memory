// After pnpm build, run with node --expose-gc scripts/bench-similar-pairs.mjs.
// Synthetic, deterministic compacted state isolates candidate generation and ranking.
import { similarPairSteps } from '../packages/memory/dist/retrieval/knowledge-index/pairs.js';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';

if (!global.gc) throw new Error('Use node --expose-gc');
// Include typed-array backing stores, which V8 accounts outside heapUsed.
function memoryBytes() {
    const { heapUsed, arrayBuffers } = process.memoryUsage();
    return heapUsed + arrayBuffers;
}
for (const [mode, count] of [['exact', 700], ['exact', 10000], ['exact', 40000], ['graph', 10000]]) {
    const dims = 32;
    let seed = 42;
    const ids = Array.from({ length: count }, (_, i) => String(i).padStart(6, '0'));
    const codes = ids.map(() => Int8Array.from({ length: dims }, () => {
        seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
        return (seed >>> 24) - 128;
    }));
    const layers = mode === 'graph' ? [{
        offsets: Uint32Array.from({ length: count + 1 }, (_, i) => i * 32),
        neighbours: Uint32Array.from({ length: count * 32 }, (_, i) =>
            (count + Math.floor(i / 32) + (i % 2 ? 1 : -1) * (1 + Math.floor(i % 32 / 2))) % count),
    }] : [];
    const state = {
        dims, docs: new Map(ids.map(id => [id, { hash: id }])),
        compacted: { mode, ids, hashes: ids, codes, graph: { layers }, nodeOf: new Map(ids.map((id, i) => [id, i])) },
    };
    const times = [], heaps = [];
    let digest;
    for (let run = 0; run < 5; run++) {
        global.gc();
        const initial = memoryBytes();
        let peak = initial;
        const start = performance.now();
        const steps = similarPairSteps(state, { minSimilarity: -1, maxPairs: 10 });
        let result = steps.next();
        for (let i = 0; !result.done; i++) {
            if (i % 128 === 0) peak = Math.max(peak, memoryBytes());
            result = steps.next();
        }
        times.push(performance.now() - start);
        heaps.push((peak - initial) / 2 ** 20);
        assert.equal(result.value.length, 10);
        const hash = createHash('sha256').update(JSON.stringify(result.value)).digest('hex');
        digest ??= hash;
        assert.equal(hash, digest);
    }
    const median = values => values.sort((a,b) => a - b)[2].toFixed(2);
    console.log({ mode, count, medianMs: median(times), sampledHeapAndBuffersMiB: median(heaps), digest });
}
