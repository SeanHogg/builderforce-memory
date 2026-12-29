// Run after pnpm build. Each measurement gets a fresh process and synthetic store.
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as module from 'node:module';

const [mode, file] = process.argv.slice(2);
if (mode === '--sample') {
    let loads = 0;
    module.registerHooks?.({ load(url, context, next) {
        if (url.startsWith('file:')) loads++;
        return next(url, context);
    } });
    const start = performance.now();
    const { createLocalMemoryStoreBackend } = await import('../packages/memory-mcp/dist/backends/memory-store.js');
    const backend = await createLocalMemoryStoreBackend({ persistFile: file, semanticRecall: false });
    const ready = performance.now();
    const hit = await backend.get('fact-0');
    const lookup = performance.now();
    if (file && hit?.content !== 'Synthetic fact 0') throw new Error('Snapshot was not loaded');
    global.gc();
    const { heapUsed, rss } = process.memoryUsage();
    console.log(JSON.stringify({ readyMs: ready - start, lookupMs: lookup - ready,
        heapMiB: heapUsed / 2 ** 20, rssMiB: rss / 2 ** 20, peakMiB: process.resourceUsage().maxRSS / 1024,
        ...(module.registerHooks && { loads }) }));
} else {
    const dir = mkdtempSync(join(tmpdir(), 'bf-startup-'));
    try {
        // The last run adds a full history to every fact: the largest snapshot the default limit allows.
        for (const [facts, versions] of [[0, 0], [500, 0], [1000, 0], [1000, 5]]) {
            const path = join(dir, 'memory.json');
            writeFileSync(path, JSON.stringify(Array.from({ length: facts }, (_, i) => ({
                key: 'fact-' + i, content: 'Synthetic fact ' + i, timestamp: 1700000000000 + i, tags: ['sample'],
                ...(versions && { history: Array.from({ length: versions }, (_, v) => ({
                    content: 'Synthetic fact ' + i + ' version ' + v, validFrom: 1600000000000 + v, validTo: 1600000000001 + v,
                })) }),
            }))));
            const samples = Array.from({ length: 5 }, () => {
                const result = spawnSync(process.execPath, ['--expose-gc', fileURLToPath(import.meta.url),
                    '--sample', ...(facts ? [path] : [])], { encoding: 'utf8' });
                if (result.status !== 0) throw result.error ?? new Error(result.stderr);
                return JSON.parse(result.stdout);
            });
            const median = key => samples.map(s => s[key]).sort((a, b) => a - b)[2];
            console.log({ facts, versions, ...Object.fromEntries(Object.keys(samples[0]).map(k => [k, +median(k).toFixed(2)])) });
        }
    } finally {
        rmSync(dir, { recursive: true, force: true });
    }
}

