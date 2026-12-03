/**
 * src/contract/regression.reviewFindings.test.ts — the Opus review of AE-G077 Phases 2 and 3:
 * a partial walk retires nothing it did not see; stray retirement is an opt-in; the analyzer-output check is by key and keeps a
 * reverted ref current; the analysis identity carries the analyzers' versions and fails closed without `measured`;
 * the report names the identity it stamped and the paths it retired.
 */

import { jest } from '@jest/globals';
import { InMemoryIngestManifest } from '../ingest/IngestionPipeline.js';
import type { Extracted, ListingReport, StoredFact } from '../knowledge/model.js';
import { DOCS_PACK } from '../knowledge/packs/docs.js';
import { analysisIdentity } from '../knowledge/analysisReuse.js';
import { planDetail } from '../knowledge/plan.js';
import { srcRef } from '../knowledge/refs.js';
import { reviewDirectory } from '../knowledge/review.js';
import { args, fakeJudge, FILES, memSource, memStore, ROOT } from '../knowledge/testkit.test-util.js';

const SCOPE = { rootId: 'r', title: 'Fixture', packs: ['docs'] };
const GONE = 'bf-clean/docs/old.md';
const MEASURED = { extractorVersion: '1', toolVersions: {} };
const fact = (key: string, path: string): StoredFact => ({ key, content: key, source: 'test', importance: 1, origin: 'model', fileAnchors: [{ path }] });

async function seeded() {
    const store = memStore();
    await store.write({ scope: SCOPE, facts: [fact('claim:gone', GONE)], relations: [] });
    await store.write({ scope: SCOPE, facts: [], relations: [{ from: srcRef('r', GONE), to: 'fact:claim:gone', kind: 'about', weight: 1, origin: 'model', sourceHash: 'h' }] });
    return store;
}
const withReport = (files: Record<string, string>, report: ListingReport) => Object.assign(memSource(files), { listingReport: () => report });

describe('regression: a partial walk retires no stray', () => {
    const files = { 'a.md': '# A\n', 'docs/x.md': '# X\n' };

    it('regression: an incomplete listing (a cap hit) retires nothing', async () => {
        const detail = await planDetail(withReport(files, { incomplete: true, skippedFolders: [] }), new InMemoryIngestManifest(), [DOCS_PACK], { store: await seeded() });
        expect(detail.plan.removed).toEqual([]);
    });

    it('regression: an unreadable folder retires nothing under it, and still retires strays elsewhere', async () => {
        const store = await seeded();
        const under = await planDetail(withReport(files, { incomplete: true, skippedFolders: [{ path: 'bf-clean/docs', reason: 'unreadable' }] }), new InMemoryIngestManifest(), [DOCS_PACK], { store });
        expect(under.plan.removed).toEqual([]);
        // A complete listing whose only gap is a sibling folder: the stray outside it is still retired.
        const elsewhere = await planDetail(withReport(files, { incomplete: false, skippedFolders: [{ path: 'other', reason: 'unreadable' }] }), new InMemoryIngestManifest(), [DOCS_PACK], { store });
        expect(elsewhere.plan.removed).toEqual([GONE]);
    });

    it('a source without a listing report is taken as complete (as before)', async () => {
        const detail = await planDetail(memSource(files), new InMemoryIngestManifest(), [DOCS_PACK], { store: await seeded() });
        expect(detail.plan.removed).toEqual([GONE]);
    });
});

describe('regression: stray retirement is opt-in', () => {
    const files = { 'a.md': '# A\nalpha\n' };

    it('regression: a review with neither `keepPaths` nor `retireStrays` retires no stray', async () => {
        const store = await seeded();
        const report = await reviewDirectory(args(memSource(files), store, new InMemoryIngestManifest(), { judgement: fakeJudge() }));
        expect(await store.sourcePaths({ rootId: 'r' })).toContain(GONE);
        expect(report.retiredPaths).toBeUndefined();
    });

    it('regression: `keepPaths` given, or `retireStrays: true`, retires it and the report names the retired paths', async () => {
        const viaKeep = await seeded();
        const a = await reviewDirectory(args(memSource(files), viaKeep, new InMemoryIngestManifest(), { judgement: fakeJudge(), keepPaths: new Set() }));
        expect(await viaKeep.sourcePaths({ rootId: 'r' })).not.toContain(GONE);
        expect(a.retiredPaths).toEqual([GONE]);
        const viaFlag = await seeded();
        const b = await reviewDirectory(args(memSource(files), viaFlag, new InMemoryIngestManifest(), { judgement: fakeJudge(), retireStrays: true }));
        expect(await viaFlag.sourcePaths({ rootId: 'r' })).not.toContain(GONE);
        expect(b.retiredPaths).toEqual([GONE]);
    });
});

const OUT = (hash: string): Extracted => ({ sourceRef: `src:${ROOT}::tool/out.json`, sourceHash: hash, nodes: [], edges: [], keys: [] }) as unknown as Extracted;

describe('regression: analyzer output is checked by key and a revert keeps the ref current', () => {
    const run = (store: ReturnType<typeof memStore>, source: ReturnType<typeof memSource>, manifest: InMemoryIngestManifest, hash: string) =>
        reviewDirectory(args(source, store, manifest, { packs: [{ ...DOCS_PACK, analyzers: { analyse: async () => [OUT(hash)] } }], measured: MEASURED }));

    it('regression: no body is loaded to dedup (`getExtracted` is never called by the analyse stage)', async () => {
        const store = memStore();
        const manifest = new InMemoryIngestManifest();
        const source = memSource({ ...FILES });
        await run(store, source, manifest, 'out-1');
        const get = jest.spyOn(store, 'getExtracted');
        source.files['a.md'] = '# A\nedited\n';
        await run(store, source, manifest, 'out-1');
        expect(get.mock.calls.filter(([h]) => h === 'out-1')).toHaveLength(0);
    });

    it('regression: a revert A to B and back to A makes A current again (a ref-only update, no body write)', async () => {
        const store = memStore();
        const manifest = new InMemoryIngestManifest();
        const source = memSource({ ...FILES });
        await run(store, source, manifest, 'out-A');
        source.files['a.md'] = '# A\none\n';
        await run(store, source, manifest, 'out-B');
        expect(await store.hasExtracted('out-A', OUT('out-A').sourceRef)).toBe('held');
        expect(await store.hasExtracted('out-B', OUT('out-B').sourceRef)).toBe('current');
        const put = jest.spyOn(store, 'putExtracted');
        source.files['a.md'] = '# A\ntwo\n';
        await run(store, source, manifest, 'out-A');
        expect(put.mock.calls.filter(([h]) => h === 'out-A')).toHaveLength(0);
        expect(await store.hasExtracted('out-A', OUT('out-A').sourceRef)).toBe('current');
        expect(await store.hasExtracted('out-B', OUT('out-B').sourceRef)).toBe('held');
    });

    it('a store without `hasExtracted` is simply written to', async () => {
        const store = memStore();
        const bare = new Proxy(store, { get: (t, k) => (k === 'hasExtracted' || k === 'markExtractedCurrent' ? undefined : Reflect.get(t, k).bind?.(t) ?? Reflect.get(t, k)) });
        const put = jest.spyOn(store, 'putExtracted');
        await run(bare as never, memSource({ ...FILES }), new InMemoryIngestManifest(), 'out-1');
        expect(put.mock.calls.filter(([h]) => h === 'out-1')).toHaveLength(1);
    });
});

describe('regression: the analysis identity', () => {
    const make = (over: { measured?: unknown; version?: string; pack?: object } = {}) => analysisIdentity({
        args: {
            packs: [{ ...DOCS_PACK, analyzers: { analyse: async () => [] }, ...(over.version ? { analyzerVersion: over.version } : {}), ...over.pack }],
            ...('measured' in over ? (over.measured ? { measured: over.measured } : {}) : { measured: MEASURED }),
        },
        detail: { plan: { merkleRoot: 'm' }, extractor: { extractorKeyNow: 'k' }, planShapeVersion: 2 },
        packIds: ['docs'],
    } as never);

    it('regression: fails closed (no identity, so no reuse) when `measured` is absent', () => {
        expect(make({ measured: undefined })).toBeUndefined();
        expect(make()).toEqual(expect.any(String));
    });

    it('regression: moves with a pack analyzer\'s implementation version', () => {
        expect(make({ version: '1' })).toBe(make({ version: '1' }));
        expect(make({ version: '1' })).not.toBe(make({ version: '2' }));
        expect(make()).toBe(make()); // the default (pack id + engine constant) is stable
    });
});

describe('regression: the report names the identity it stamped', () => {
    it('regression: `analysisIdentity` is on the report of a clean run and absent when no analyzers ran', async () => {
        const manifest = new InMemoryIngestManifest();
        const pack = { ...DOCS_PACK, analyzers: { analyse: async () => [OUT('out-1')] } };
        const report = await reviewDirectory(args(memSource({ ...FILES }), memStore(), manifest, { packs: [pack], measured: MEASURED }));
        expect(report.analysisIdentity).toEqual(expect.any(String));
        const plain = await reviewDirectory(args(memSource({ ...FILES }), memStore(), new InMemoryIngestManifest()));
        expect(plain.analysisIdentity).toBeUndefined();
    });
});
