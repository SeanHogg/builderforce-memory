// Run after pnpm build. Fixed vectors isolate cache maintenance from embedding latency.
import assert from 'node:assert/strict';
import { SemanticCache } from '../packages/memory/dist/cache/SemanticCache.js';
import { createModelLimiter } from '../packages/memory/dist/knowledge/modelLimiter.js';

const vector = new Float32Array([1, 0]);
const embed = async () => vector;
const median = xs => Number(xs.sort((a, b) => a - b)[2].toFixed(2));
for (const n of [500, 5000, 20000]) {
    const writes = [], expiry = [], aborts = [];
    for (let run = 0; run < 5; run++) {
        const cache = new SemanticCache({ embed, maxEntries: n, ttlMs: 1000 });
        const now = Date.now;
        try {
            let clock = 0;
            Date.now = () => clock;
            for (let i = 0; i < n; i++) await cache.store('q', 'old');
            const start = performance.now();
            for (let i = 0; i < n; i++) {
                clock = i < n / 2 ? 100 : 200;
                await cache.store('q', String(i));
            }
            writes.push(performance.now() - start);
            clock = 1150;
            const lookup = performance.now();
            const hit = await cache.lookup('q');
            expiry.push(performance.now() - lookup);
            assert.equal(cache.size, n / 2);
            assert.equal(hit.response, String(n - 1));
        } finally {
            Date.now = now;
        }
        const limiter = createModelLimiter(1);
        const controller = new AbortController();
        const first = limiter.run(async () => 1);
        const pending = Array.from({ length: n }, () => limiter.run(async () => 2, controller.signal).catch(() => 0));
        const start = performance.now();
        controller.abort();
        aborts.push(performance.now() - start);
        assert.equal(await first, 1);
        assert.ok((await Promise.all(pending)).every(x => x === 0));
    }
    console.log({ n, replaceMs: median(writes), expireMs: median(expiry), cancelMs: median(aborts) });
}
