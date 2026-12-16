/**
 * src/contract/regression.storeAnalysedCooperative.test.ts — two per-item await loops that a host store answering in microtasks
 * turned into ONE macrotask on the host thread (VSIX extension-host perf gate): the review's `storeAnalysed` (every analyzer output
 * through `hasExtracted` / `putExtracted`) and the row store's body `preload`. Both now hand the event loop back through THE
 * cooperative budget (cooperative.ts). The budget is injected, so no test depends on timing.
 */

import type { CooperativeBudget } from '../knowledge/cooperative.js';
import type { Extracted, KnowledgeStore, NodeRef } from '../knowledge/model.js';
import type { ReviewContext } from '../knowledge/reviewContext.js';
import { storeAnalysed } from '../knowledge/reviewAnalyse.js';
import type { RowPersistence } from '../knowledge/stores/rowDelta.js';
import { RowMemory } from '../knowledge/stores/rowMemory.js';
import { RowSync } from '../knowledge/stores/rowSync.js';

const output = (i: number): Extracted => ({ sourceRef: `src:a::f${i}.md` as NodeRef, sourceHash: `h${i}`, nodes: [], edges: [], keys: [] });

/** A budget that is spent once `spend()` was called, and pauses by recording `pause` in `events`. */
function scriptedBudget(events: string[], onPause: () => void = () => undefined): CooperativeBudget & { spend(): void } {
    let spent = false;
    return {
        spend: () => { spent = true; },
        due: () => spent,
        pause: async () => { events.push('pause'); spent = false; onPause(); },
    };
}

/** A store that answers in microtasks (the shape that made the loop one macrotask) and spends the budget every `every` puts. */
function microtaskStore(events: string[], budget: { spend(): void }, every: number, standing: (h: string) => 'current' | 'held' | 'absent' = () => 'absent'): KnowledgeStore {
    let puts = 0;
    return {
        async hasExtracted(hash: string) { return standing(hash); },
        async markExtractedCurrent(hash: string) { events.push(`current:${hash}`); },
        async putExtracted(hash: string) {
            events.push(`put:${hash}`);
            if (++puts % every === 0) budget.spend();
        },
    } as unknown as KnowledgeStore;
}

const contextOf = (store: KnowledgeStore, signal?: AbortSignal): ReviewContext =>
    ({ args: { store, ...(signal ? { signal } : {}) }, report: { extracted: 0 } }) as unknown as ReviewContext;

describe('regression: storeAnalysed is cooperative', () => {
    it('regression: storeAnalysed yields once the cooperative budget is spent', async () => {
        const events: string[] = [];
        const budget = scriptedBudget(events);
        const c = contextOf(microtaskStore(events, budget, 3));
        // Two packs' outputs: the budget spans packs (one loop over every output).
        await storeAnalysed(c, [[output(0), output(1)], [output(2), output(3), output(4), output(5), output(6)]], budget);
        expect(events).toEqual(['put:h0', 'put:h1', 'put:h2', 'pause', 'put:h3', 'put:h4', 'put:h5', 'pause', 'put:h6']);
        expect(c.report.extracted).toBe(7);
    });

    it('regression: a budget never spent never pauses, and every output is stored', async () => {
        const events: string[] = [];
        const budget: CooperativeBudget = { due: () => false, pause: async () => { throw new Error('unspent budget paused'); } };
        const c = contextOf(microtaskStore(events, { spend: () => undefined }, 1));
        await storeAnalysed(c, [[output(0), output(1), output(2)]], budget);
        expect(events).toEqual(['put:h0', 'put:h1', 'put:h2']);
        expect(c.report.extracted).toBe(3);
    });

    it('regression: outputs the store already holds still count toward the budget (current skipped, held re-marked)', async () => {
        const events: string[] = [];
        const budget: CooperativeBudget = { due: () => true, pause: async () => { events.push('pause'); } };
        const standing = (h: string) => (h === 'h0' ? 'current' : h === 'h1' ? 'held' : 'absent');
        const c = contextOf(microtaskStore(events, { spend: () => undefined }, 1, standing));
        await storeAnalysed(c, [[output(0), output(1), output(2)]], budget);
        expect(events).toEqual(['pause', 'pause', 'current:h1', 'pause', 'put:h2']);
        expect(c.report.extracted).toBe(1);
    });

    it('regression: an abort seen after a pause stops storing (the caller marks the run aborted, so no stamp is saved)', async () => {
        const events: string[] = [];
        const ctrl = new AbortController();
        const budget = scriptedBudget(events, () => ctrl.abort());
        const c = contextOf(microtaskStore(events, budget, 2), ctrl.signal);
        await storeAnalysed(c, [[output(0), output(1), output(2), output(3)]], budget);
        expect(events).toEqual(['put:h0', 'put:h1', 'pause']);
        expect(c.report.extracted).toBe(2);
    });
});

describe('regression: the row store preload is cooperative', () => {
    it('regression: RowSync.preload checks the budget between chunks and still reads every body', async () => {
        const events: string[] = [];
        let mem = new RowMemory();
        const rows: RowPersistence = {
            async load() { return undefined; },
            async apply() { return { generation: 1 }; },
            async loadExtracted(hash: string) { events.push('read'); return [output(Number(hash.slice(1)))]; },
        };
        const sync = new RowSync(rows, {
            mem: () => mem, setMem: (m) => { mem = m; }, enqueue: (t) => t(), chain: (s) => s(), inBatch: () => false, busy: () => false,
            nowMs: () => 0, reloadEveryMs: 0,
        });
        const budget: CooperativeBudget = { due: () => true, pause: async () => { events.push('pause'); } };
        const hashes = Array.from({ length: 130 }, (_, i) => `h${i}`);
        await sync.preload(hashes, budget);
        // Chunks of 64: a pause before each of the three chunks (64, 64, 2), never inside one.
        const read = (n: number) => Array.from({ length: n }, () => 'read');
        expect(events).toEqual(['pause', ...read(64), 'pause', ...read(64), 'pause', ...read(2)]);
        for (const h of hashes) expect(mem.extracted.has(h)).toBe(true);
    });
});
