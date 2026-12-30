// Run after pnpm build. Exercise the file adapter's transaction layer without disk I/O.
import assert from 'node:assert/strict';
import { FileTransaction, emptyDocument } from '../packages/memory/dist/storage/fileTransaction.js';
import { markSynced } from '../packages/memory/dist/storage/syncJournal.js';
import { importInto } from '../packages/memory/dist/storage/factImport.js';

const count = 5000;
const imports = [];
const acknowledgements = [];
for (let run = 0; run < 3; run++) {
    const doc = emptyDocument();
    const storage = { transact: (_stores, _mode, fn) => fn(new FileTransaction(doc)) };
    const entries = Array.from({ length: count }, (_, i) => ({ key: 'k' + i, content: 'c', timestamp: i }));
    const start = performance.now();
    await importInto(storage, { contextId: 'x', syncEnabled: true }, undefined, entries, 'overwrite');
    imports.push(performance.now() - start);
    assert.equal(doc.journal.length, count);
    const ackStart = performance.now();
    await markSynced(storage, doc.journal.map(entry => entry.opId).reverse());
    acknowledgements.push(performance.now() - ackStart);
    assert.equal(doc.facts.length, count);
    assert.equal(doc.journal.length, 0);
    assert.ok(doc.facts.every(row => !row.pendingSync));
}
const median = values => values.sort((a, b) => a - b)[1];
console.log({ count, importMs: median(imports), acknowledgementMs: median(acknowledgements) });
