// Run in a fresh process so the module cache starts empty.
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';

const files = new Set();
const hooks = registerHooks({
    load(url, context, next) {
        if (url.startsWith('file:')) files.add(url);
        return next(url, context);
    },
});
const { createLocalMemoryStoreBackend } = await import('../packages/memory-mcp/dist/backends/memory-store.js');
await createLocalMemoryStoreBackend({ semanticRecall: false });
hooks.deregister();

const { similarPairSteps } = await import('../packages/memory/dist/retrieval/knowledge-index/pairs.js');

// Count numeric-length allocations only during the synchronous query. Exclude
// fixture setup and views of existing buffers. This runs in an isolated process.
function measure(iterator) {
    let bytes = 0, steps = 0;
    const originals = new Map();
    try {
        for (const name of Object.getOwnPropertyNames(globalThis).sort()) {
            const ctor = Object.getOwnPropertyDescriptor(globalThis, name)?.value;
            if (typeof ctor !== 'function' || !ctor.BYTES_PER_ELEMENT) continue;
            originals.set(name, ctor);
            globalThis[name] = new Proxy(ctor, {
                construct(target, args, newTarget) {
                    const array = Reflect.construct(target, args, newTarget);
                    if (typeof args[0] === 'number') bytes += array.byteLength;
                    return array;
                },
            });
        }
        assert.ok(originals.has('Float64Array'));
        let result = iterator.next();
        while (!result.done) {
            steps++;
            result = iterator.next();
        }
        return { bytes, steps, pairs: result.value };
    } finally {
        for (const [name, ctor] of originals) globalThis[name] = ctor;
    }
}

// Insert unrelated IDs on both sides of a fixed prefix, shifting node numbers.
// A sparse upper layer contributes a unique pair. Edges crossing the range must be ignored.
function sample(mode, padding) {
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
    const stats = measure(similarPairSteps({ dims: 1, docs, compacted },
        { idPrefix: 'm', minSimilarity: 0, maxPairs: 100 }));
    const expected = [];
    for (let i = 0; i < 10; i++) {
        for (let j = i + 1; j < 10; j++) {
            if (mode === 'exact' || j === i + 1 || (i === 0 && j === 9)) {
                expected.push({ a: 'm' + i, b: 'm' + j, similarity: 1 });
            }
        }
    }
    assert.deepEqual(stats.pairs, expected);
    return { bytes: stats.bytes, steps: stats.steps };
}

const queries = ['exact', 'graph'].map(mode => ({
    mode, small: sample(mode, 100), large: sample(mode, 50_000),
}));
console.log(JSON.stringify({ modules: files.size, queries }));
