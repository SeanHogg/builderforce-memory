// Exercise the default Node promises port, including write contention and recovery.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { NodeFileStorageAdapter } from '../packages/memory/dist/storage/nodeFileAdapter.js';

const dir = await mkdtemp(join(tmpdir(), 'bf-node-storage-'));
const file = join(dir, 'facts.json');
const open = () => NodeFileStorageAdapter.open(file, { watchIntervalMs: 0 });
try {
    const start = performance.now();
    const adapters = await Promise.all([open(), open()]);
    const ready = performance.now();
    const count = 40;
    const results = await Promise.allSettled(Array.from({ length: count }, (_, i) => {
        const id = 'key-' + i;
        return adapters[i % 2].transact(['facts'], 'readwrite', tx => tx.put('facts', { id, key: id, content: id }));
    }));
    for (const result of results) if (result.status === 'rejected') throw result.reason;
    const saved = performance.now();
    const doc = JSON.parse(await readFile(file, 'utf8'));
    assert.equal(new Set(doc.facts.map(row => row.id)).size, count);
    for (const adapter of adapters) adapter.close();
    await writeFile(file + '.tmp', JSON.stringify(doc));
    await writeFile(file, '{');
    const recovered = await open();
    assert.equal(await recovered.transact(['facts'], 'readonly', tx => tx.count('facts')), count);
    recovered.close();
    console.log({ count, openMs: ready - start, durableWritesMs: saved - ready });
} finally {
    await rm(dir, { recursive: true, force: true });
}
