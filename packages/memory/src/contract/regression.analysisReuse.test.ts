/**
 * src/contract/regression.analysisReuse.test.ts — a review of an unchanged tree ran every pack's analyzers again and rewrote every
 * analyzer extract (AE-G077 Phase 3: 150 s in "analyse" for 0 changed files). The analyzers' identity (the plan's Merkle root, the layers,
 * the extractor key, what the host measures with) is stamped in the manifest once they finish cleanly; the next review with the same
 * identity, nothing changed and nothing removed calls no analyzer and writes no extract, and an analyzer's output the store already holds
 * is never written again.
 */

import { jest } from '@jest/globals';
import { InMemoryIngestManifest } from '../ingest/IngestionPipeline.js';
import type { Extracted, KnowledgePack } from '../knowledge/model.js';
import { DOCS_PACK } from '../knowledge/packs/docs.js';
import { analysedManifestKey, analysisIdentity } from '../knowledge/analysisReuse.js';
import { planDetail } from '../knowledge/plan.js';
import { reviewDirectory } from '../knowledge/review.js';
import type { ReviewStep } from '../knowledge/reviewRunModel.js';
import { args, FILES, memSource, memStore, ROOT } from '../knowledge/testkit.test-util.js';

const OUT = (hash: string): Extracted => ({ sourceRef: `src:${ROOT}::tool/out.json`, sourceHash: hash, nodes: [], edges: [], keys: [] }) as unknown as Extracted;

/** A docs pack with an analyzer that counts its calls. */
function analysing(hash = 'out-1', fail = false) {
    const analyse = jest.fn(async (): Promise<Extracted[]> => { if (fail) throw new Error('boom'); return [OUT(hash)]; });
    const pack: KnowledgePack = { ...DOCS_PACK, analyzers: { analyse } };
    return { analyse, pack };
}

const MEASURED = { extractorVersion: '1', toolVersions: {} };
async function review(source: ReturnType<typeof memSource>, store: ReturnType<typeof memStore>, manifest: InMemoryIngestManifest, pack: KnowledgePack, extra = {}) {
    const steps: ReviewStep[] = [];
    const report = await reviewDirectory(args(source, store, manifest, { packs: [pack], measured: MEASURED, onStep: (s) => steps.push(s), ...extra }));
    return { report, steps };
}

describe('regression: a 0-change review calls no analyzer and writes no extract', () => {
    it('regression: the second review of an unchanged tree runs no analyzer, writes no extract and closes `analyse` as reused', async () => {
        const source = memSource({ ...FILES });
        const store = memStore();
        const manifest = new InMemoryIngestManifest();
        const { analyse, pack } = analysing();
        const first = await review(source, store, manifest, pack);
        expect(analyse).toHaveBeenCalledTimes(1);
        expect(first.report.analysisReused).toBeUndefined();

        const put = jest.spyOn(store, 'putExtracted');
        const progress: Array<{ phase: string; done: number; total: number }> = [];
        const second = await review(source, store, manifest, pack, { onProgress: (p: { phase: string; done: number; total: number }) => progress.push(p) });
        expect(analyse).toHaveBeenCalledTimes(1);
        expect(put).not.toHaveBeenCalled();
        expect(second.report.analysisReused).toBe(true);
        expect(second.report.extracted).toBe(0);
        expect(second.steps.filter((s) => s.phase === 'analyse')).toEqual([{ path: 'analyzer:*', phase: 'analyse', ms: 0, outcome: 'cached', reason: 'reused' }]);
        expect(progress.filter((p) => p.phase === 'analyse').at(-1)).toEqual({ phase: 'analyse', done: 1, total: 1 });
    });

    it('survives a host restart: the stamp is in the manifest, not in memory', async () => {
        const source = memSource({ ...FILES });
        const store = memStore();
        const manifest = new InMemoryIngestManifest();
        const { pack } = analysing();
        await review(source, store, manifest, pack);
        const fresh = analysing(); // a new process: new analyzer, same persisted manifest and store
        const again = await review(source, store, manifest, fresh.pack);
        expect(fresh.analyse).not.toHaveBeenCalled();
        expect(again.report.analysisReused).toBe(true);
    });

    it('analyses again when a file changed, when one was removed, when forced, or when the layers moved', async () => {
        const source = memSource({ ...FILES });
        const store = memStore();
        const manifest = new InMemoryIngestManifest();
        const { analyse, pack } = analysing();
        await review(source, store, manifest, pack);

        source.files['a.md'] = '# A\nchanged\n';
        expect((await review(source, store, manifest, pack)).report.analysisReused).toBeUndefined();
        expect(analyse).toHaveBeenCalledTimes(2);

        delete source.files['c.md'];
        expect((await review(source, store, manifest, pack)).report.analysisReused).toBeUndefined();
        expect(analyse).toHaveBeenCalledTimes(3);

        expect((await review(source, store, manifest, pack, { force: true })).report.analysisReused).toBeUndefined();
        expect(analyse).toHaveBeenCalledTimes(4);

        const layered: KnowledgePack = { ...pack, partitions: { partitions: [{ name: 'core', match: ['src/**'] }] } as never };
        expect((await review(source, store, manifest, layered)).report.analysisReused).toBeUndefined();
        expect(analyse).toHaveBeenCalledTimes(5);
    });

    it('a failed analyzer clears the stamp, so the next review of the unchanged tree analyses again', async () => {
        const source = memSource({ ...FILES });
        const store = memStore();
        const manifest = new InMemoryIngestManifest();
        const failing = analysing('out-1', true);
        await review(source, store, manifest, failing.pack);
        expect(await manifest.get(analysedManifestKey(ROOT))).toEqual([]);
        const healthy = analysing();
        const next = await review(source, store, manifest, healthy.pack);
        expect(healthy.analyse).toHaveBeenCalledTimes(1);
        expect(next.report.analysisReused).toBeUndefined();
    });

    it('a stopped run leaves the stamp as it was', async () => {
        const source = memSource({ ...FILES });
        const store = memStore();
        const manifest = new InMemoryIngestManifest();
        const { pack } = analysing();
        await review(source, store, manifest, pack);
        const stamped = await manifest.get(analysedManifestKey(ROOT));
        expect(stamped).toHaveLength(1);
        source.files['a.md'] = '# A\nedited\n';
        const stop = new AbortController();
        stop.abort();
        await review(source, store, manifest, pack, { signal: stop.signal });
        expect(await manifest.get(analysedManifestKey(ROOT))).toEqual(stamped);
    });
});

describe('regression: the plan digest (the tree identity a host keys its analysis on)', () => {
    it('regression: `merkleRoot` is stable for the same listing and changes when one file hash changes', async () => {
        const rootOf = async (files: Record<string, string>) =>
            (await planDetail(memSource(files), new InMemoryIngestManifest(), [DOCS_PACK])).plan.merkleRoot;
        const a = await rootOf({ ...FILES });
        expect(a).toEqual(expect.any(String));
        expect(await rootOf({ ...FILES })).toBe(a);
        expect(await rootOf({ ...FILES, 'a.md': '# A\nchanged\n' })).not.toBe(a);
    });
});

describe('analysis identity (unit)', () => {
    it('is undefined without a Merkle root, without analyzers, and for a forced or sliced run', () => {
        const base = {
            args: { packs: [{ ...DOCS_PACK, analyzers: { analyse: async () => [] } }], measured: MEASURED },
            detail: { plan: { merkleRoot: 'm' }, extractor: { extractorKeyNow: 'k' }, planShapeVersion: 2 },
            packIds: ['docs'],
        };
        const id = (over: Record<string, unknown>, detail: Record<string, unknown> = {}) =>
            analysisIdentity({ ...base, ...over, args: { ...base.args, ...(over.args as object) }, detail: { ...base.detail, ...detail } } as never);
        expect(id({})).toEqual(expect.any(String));
        expect(id({}, { plan: {} })).toBeUndefined();
        expect(id({ args: { packs: [DOCS_PACK] } })).toBeUndefined();
        expect(id({ args: { force: true } })).toBeUndefined();
        expect(id({ args: { only: ['a.md'] } })).toBeUndefined();
    });

    it('moves with the Merkle root, the extractor key and the measurement, and with nothing else', () => {
        const make = (root: string, key: string, measured?: unknown) => analysisIdentity({
            args: { packs: [{ ...DOCS_PACK, analyzers: { analyse: async () => [] } }], measured: measured ?? MEASURED },
            detail: { plan: { merkleRoot: root }, extractor: { extractorKeyNow: key }, planShapeVersion: 2 },
            packIds: ['docs'],
        } as never);
        expect(make('m', 'k')).toBe(make('m', 'k'));
        expect(make('m', 'k')).not.toBe(make('m2', 'k'));
        expect(make('m', 'k')).not.toBe(make('m', 'k2'));
        expect(make('m', 'k')).not.toBe(make('m', 'k', { tools: { knip: '1' } }));
    });
});

describe('regression: analyzer output is stored by delta', () => {
    it('regression: an output the store already holds is not written again, a new one is', async () => {
        const source = memSource({ ...FILES });
        const store = memStore();
        const manifest = new InMemoryIngestManifest();
        const same = analysing('out-1');
        await review(source, store, manifest, same.pack);
        const put = jest.spyOn(store, 'putExtracted');
        source.files['a.md'] = '# A\nedited\n'; // the tree moved: the analyzer runs again, producing the SAME output
        await review(source, store, manifest, same.pack);
        expect(same.analyse).toHaveBeenCalledTimes(2);
        expect(put.mock.calls.filter(([hash]) => hash === 'out-1')).toHaveLength(0); // the analyzer output was already there
        const moved = analysing('out-2');
        source.files['a.md'] = '# A\nedited again\n';
        await review(source, store, manifest, moved.pack);
        expect(put.mock.calls.filter(([hash]) => hash === 'out-2')).toHaveLength(1);
    });
});
