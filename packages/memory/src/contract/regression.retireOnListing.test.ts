/**
 * src/contract/regression.retireOnListing.test.ts — the review's plan diffed the fresh listing only against its own manifest, so keys the
 * store held for paths that no longer exist (a deleted folder, a clone removed long ago) were never retired and stayed on the host's heap
 * and in the host's rows forever (AE-G077 Phase 2). The plan's `removed` is now every stored key under the root whose path the listing
 * lacks, and the review's retire reaches every store: facts, relations, extract references and bodies, and (through the replicated
 * store's `markStale`) the platform's pulled rows.
 */

import { InMemoryIngestManifest } from '../ingest/IngestionPipeline.js';
import type { Extracted, KnowledgeStore, StoredFact, StoredRelation } from '../knowledge/model.js';
import { DOCS_PACK } from '../knowledge/packs/docs.js';
import { planDetail, refreshPlan } from '../knowledge/plan.js';
import { srcRef } from '../knowledge/refs.js';
import { reviewDirectory } from '../knowledge/review.js';
import { ExtractRefs } from '../knowledge/stores/extractRefs.js';
import { LocalSnapshotStore, type RowChange, type RowPersistence } from '../knowledge/stores/localSnapshotStore.js';
import { args, fakeJudge, memSource, memStore } from '../knowledge/testkit.test-util.js';

const SCOPE = { rootId: 'r', title: 'Fixture', packs: ['docs'] };
const GONE = 'bf-clean/docs/old.md';
const hashOf = (i: number) => `${i}`.padStart(64, '0');
const body = (hash: string, ...refs: string[]): Extracted[] =>
    refs.map((sourceRef) => ({ sourceRef, sourceHash: hash, nodes: [], edges: [], keys: [] }) as unknown as Extracted);
const fact = (key: string, ...paths: string[]): StoredFact => ({ key, content: key, source: 'test', importance: 1, origin: 'model', fileAnchors: paths.map((path) => ({ path })) });
const rel = (from: string, to: string): StoredRelation => ({ from, to, kind: 'about', weight: 1, origin: 'model', sourceHash: 'h' });

/** A store holding knowledge of a live file, of a deleted clone's file, and of an area (a folder) a live file sits in. */
async function seeded(): Promise<LocalSnapshotStore> {
    const store = memStore();
    await store.write({
        scope: SCOPE,
        facts: [fact('claim:live', 'a.md'), fact('claim:gone', GONE), fact('claim:both', 'a.md', GONE)],
        relations: [rel(srcRef('r', 'a.md'), 'fact:claim:live'), rel(srcRef('r', GONE), 'fact:claim:gone'), rel(srcRef('r', 'docs'), 'fact:claim:live')],
    });
    await store.putExtracted(hashOf(1), body(hashOf(1), srcRef('r', GONE)));
    await store.putExtracted(hashOf(2), body(hashOf(2), srcRef('r', 'a.md')));
    return store;
}

describe('regression: the plan retires every stored key whose path the listing lacks', () => {
    it('regression: a path the store holds keys for but neither the listing nor the manifest names is in `removed`', async () => {
        const store = await seeded();
        const source = memSource({ 'a.md': '# A\n', 'docs/x.md': '# X\n' });
        const withStore = await planDetail(source, new InMemoryIngestManifest(), [DOCS_PACK], { store });
        expect(withStore.plan.removed).toEqual([GONE]);
        // Without the store the plan is the manifest diff alone, as before.
        expect((await planDetail(source, new InMemoryIngestManifest(), [DOCS_PACK])).plan.removed).toEqual([]);
    });

    it('never takes a listed file, a folder a listed file sits in, a `keepPaths` path, or a non-file ref for a stray', async () => {
        const store = await seeded();
        await store.write({ scope: SCOPE, facts: [], relations: [rel(srcRef('r', 'tool/out.json'), 'fact:claim:live'), rel(srcRef('r', ''), 'fact:claim:live')] });
        const source = memSource({ 'a.md': '# A\n', 'docs/x.md': '# X\n' });
        const detail = await planDetail(source, new InMemoryIngestManifest(), [DOCS_PACK], { store, keepPaths: new Set(['tool/out.json']) });
        expect(detail.plan.removed).toEqual([GONE]); // 'docs' is an area, 'tool/out.json' is kept, '' is no file
    });

    it('lists a manifest-removed path once even when the store also holds keys for it', async () => {
        const store = await seeded();
        const manifest = new InMemoryIngestManifest();
        await manifest.set('knowledge:r', [{ id: GONE, hash: 'old' }, { id: 'a.md', hash: 'x' }] as never);
        const detail = await planDetail(memSource({ 'a.md': '# A\n', 'docs/x.md': '# X\n' }), manifest, [DOCS_PACK], { store });
        expect(detail.plan.removed).toEqual([GONE]);
    });

    it('refreshPlan (Continue) keeps a stray the manifest never named, and drops a manifest-removed path once it left the manifest', async () => {
        const store = await seeded();
        const manifest = new InMemoryIngestManifest();
        await manifest.set('knowledge:r', [{ id: 'in-manifest-gone.md', hash: 'old' }, { id: 'a.md', hash: 'x' }] as never);
        const detail = await planDetail(memSource({ 'a.md': '# A\n', 'docs/x.md': '# X\n' }), manifest, [DOCS_PACK], { store });
        expect(detail.plan.removed).toEqual([GONE, 'in-manifest-gone.md']);
        await manifest.set('knowledge:r', [{ id: 'a.md', hash: 'x' }] as never);
        expect((await refreshPlan(detail, manifest)).plan.removed).toEqual([GONE]);
    });

    it('regression: a review retires a deleted folder\'s keys from every store: facts, relations, anchors, extract references and bodies', async () => {
        const store = await seeded();
        const source = memSource({ 'a.md': '# A\nalpha\n', 'docs/x.md': '# X\nx\n' });
        const detail = await planDetail(source, new InMemoryIngestManifest(), [DOCS_PACK], { store });
        const stale: string[] = [];
        // The store as a replicated store sees it: every member the review uses, with markStale observed.
        const probe: KnowledgeStore = {
            scopes: () => store.scopes(), facts: (s) => store.facts(s), relations: (s) => store.relations(s), write: (b) => store.write(b),
            markStale: async (scope, sourceRef, hash) => { stale.push(`${sourceRef}@${hash}`); return store.markStale(scope, sourceRef, hash); },
            sourcePaths: (s) => store.sourcePaths(s), dropSources: (s, p) => store.dropSources(s, p),
            getExtracted: (h) => store.getExtracted(h), putExtracted: (h, e) => store.putExtracted(h, e), preloadExtracted: (h) => store.preloadExtracted(h),
            markRecheck: (h) => store.markRecheck(h), recheckHashes: () => store.recheckHashes(), clearRecheck: (h) => store.clearRecheck(h), hasRecheck: (h) => store.hasRecheck(h),
            batched: (w) => store.batched(w),
        };
        await reviewDirectory(args(source, probe, new InMemoryIngestManifest(), { judgement: fakeJudge(), plan: detail }));

        expect(await store.sourcePaths({ rootId: 'r' })).not.toContain(GONE);
        const facts = await store.facts({ rootId: 'r' });
        expect(facts.map((f) => f.key)).not.toContain('claim:gone');
        expect(facts.find((f) => f.key === 'claim:both')!.fileAnchors).toEqual([{ path: 'a.md' }]); // another source still backs it
        expect(facts.map((f) => f.key)).toContain('claim:live');
        const rels = await store.relations({ rootId: 'r' });
        expect(rels.some((r) => r.from === srcRef('r', GONE) || r.to === srcRef('r', GONE))).toBe(false);
        expect(rels.some((r) => r.from === srcRef('r', 'a.md'))).toBe(true);
        expect(await store.getExtracted(hashOf(1))).toBeUndefined(); // the body only the deleted clone referenced
        expect(await store.getExtracted(hashOf(2))).toBeDefined();
        // A replicated store learns of the removal through markStale at no hash (it queues the platform's delete).
        expect(stale).toContain(`${srcRef('r', GONE)}@`);
    });

    it('regression: a one-pass review with NO plan retires the deleted folder\'s keys too (openReview plans with its store), and keeps a `keepPaths` source', async () => {
        const store = await seeded();
        await store.write({ scope: SCOPE, facts: [], relations: [rel(srcRef('r', 'tool/out.json'), 'fact:claim:live')] });
        const source = memSource({ 'a.md': '# A\nalpha\n', 'docs/x.md': '# X\nx\n' });
        await reviewDirectory(args(source, store, new InMemoryIngestManifest(), { judgement: fakeJudge(), keepPaths: new Set(['tool/out.json']) }));

        const paths = await store.sourcePaths({ rootId: 'r' });
        expect(paths).not.toContain(GONE);
        expect(paths).toContain('tool/out.json');
        expect((await store.facts({ rootId: 'r' })).map((f) => f.key)).not.toContain('claim:gone');
        expect(await store.getExtracted(hashOf(1))).toBeUndefined();
    });

    it('a review with no plan retires the stray when it opts in with `retireStrays` (an unnamed source is not protected)', async () => {
        const store = await seeded();
        await reviewDirectory(args(memSource({ 'a.md': '# A\nalpha\n', 'docs/x.md': '# X\nx\n' }), store, new InMemoryIngestManifest(), { judgement: fakeJudge(), retireStrays: true }));
        expect(await store.sourcePaths({ rootId: 'r' })).not.toContain(GONE);
    });
});

/** A map-backed row host that records each apply. */
function rowHost(): RowPersistence & { applies: RowChange[] } {
    const applies: RowChange[] = [];
    return {
        applies,
        async load() { return undefined; },
        async apply(change) { applies.push(change); return { generation: applies.length }; },
        async loadExtracted() { return undefined; },
    };
}

describe('LocalSnapshotStore.sourcePaths / dropSources', () => {
    it('names the paths of relations, fact anchors and extract references by key alone, and only under the scope\'s root', async () => {
        const store = await seeded();
        await store.write({ scope: { ...SCOPE, rootId: 'other' }, facts: [fact('claim:o', 'elsewhere.md')], relations: [] });
        expect((await store.sourcePaths({ rootId: 'r' })).sort()).toEqual(['a.md', 'bf-clean/docs/old.md', 'docs']);
        expect(await store.sourcePaths({ rootId: 'other' })).toEqual(['elsewhere.md']);
    });

    it('drops what is held only for the gone paths and persists the deletes as rows', async () => {
        const rows = rowHost();
        const store = new LocalSnapshotStore(undefined, { rows });
        await store.write({ scope: SCOPE, facts: [fact('claim:gone', GONE), fact('claim:both', 'a.md', GONE)], relations: [rel(srcRef('r', GONE), 'fact:claim:gone')] });
        await store.putExtracted(hashOf(1), body(hashOf(1), srcRef('r', GONE)));
        await store.dropSources({ rootId: 'r' }, [GONE]);
        const change = rows.applies.at(-1)!;
        expect(change.deletes.facts).toEqual([['r', 'claim:gone']]);
        expect(change.deletes.relations).toEqual([['r', srcRef('r', GONE), 'fact:claim:gone', 'about']]);
        expect(change.deletes.extracted).toEqual([hashOf(1)]);
        expect(change.upserts.facts.map(([, f]) => [f.key, f.fileAnchors])).toEqual([['claim:both', [{ path: 'a.md' }]]]);
        expect(await store.sourcePaths({ rootId: 'r' })).toEqual(['a.md']);
    });

    it('a call with no paths changes nothing', async () => {
        const rows = rowHost();
        const store = new LocalSnapshotStore(undefined, { rows });
        await store.write({ scope: SCOPE, facts: [fact('claim:x', 'a.md')], relations: [] });
        const applied = rows.applies.length;
        await store.dropSources({ rootId: 'r' }, []);
        expect(rows.applies.length).toBe(applied);
    });
});

describe('ExtractRefs.sourceRefs / dropSources', () => {
    it('lists tracked source refs (a root-level output\'s tag stripped) and forgets the gone ones, returning the bodies nothing needs any more', () => {
        const refs = new ExtractRefs();
        refs.seed(hashOf(1), ['src:r::gone.md']);
        refs.seed(hashOf(2), ['src:r::live.md', 'src:r::gone.md']);
        refs.seed('~cov:1', ['src:r::gone.md']);
        expect([...refs.sourceRefs()].sort()).toEqual(['src:r::gone.md', 'src:r::live.md']);
        const evicted = refs.dropSources((ref) => ref === 'src:r::gone.md');
        expect(evicted.sort()).toEqual([hashOf(1), '~cov:1'].sort());
        expect(refs.has(hashOf(2))).toBe(true); // still current for live.md
        expect([...refs.sourceRefs()]).toEqual(['src:r::live.md']);
    });

    it('forgets a source\'s previous body too', () => {
        const refs = new ExtractRefs();
        refs.put(hashOf(1), body(hashOf(1), 'src:r::a.md'));
        refs.put(hashOf(2), body(hashOf(2), 'src:r::a.md')); // hashOf(1) is now the grace (previous) body
        expect(refs.has(hashOf(1))).toBe(true);
        expect(refs.dropSources((ref) => ref === 'src:r::a.md').sort()).toEqual([hashOf(1), hashOf(2)]);
        expect(refs.size).toBe(0);
    });
});
