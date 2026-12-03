/**
 * knowledge/plan.ts — `planReview`: the confirm chip's numbers (PRD 38 §4.3).
 *
 * A walk plus a manifest diff by hash, nothing more: a file whose hash is unchanged is
 * never read. The only reads are the ignore files (`.builderforce/ignore` and every
 * `.gitignore`, a nested one scoped to its folder) when the listing has them. Binary files
 * (by extension — pdf/office only when a host parser claims their media type) are planned as
 * ASSETS (never read; the review writes their file node); oversized files and files no pack
 * accepts are skipped with a reason.
 */

import type { IngestManifest } from '../ingest/types.js';
import type { DirectorySource, KnowledgePack, KnowledgeStore, ListingReport, ReviewPlan } from './model.js';
import { canonicalListing, merkleTree, type MerkleTree } from './merkle.js';
import { carriedOwed, type ExtractorState, isOwed, loadExtractorState, owedCalls, withDocuments, withExtractorKey } from './owedFiles.js';
import {
    claimedDocumentExts, compareManifestKey, composePacks, DEFAULT_MAX_FILE_BYTES, filesManifestKey, ignoreMatcher, ignoreSourcesOf,
    isAssetPath, isDocumentPath, manifestMap, resolveDocument, stubSource,
} from './sources.js';
import { compareStr, FALLBACK_PACK_ID, isRootFilePath, sortBy } from './refs.js';
import { cooperativeBudget } from './cooperative.js';

/** ≈ bytes per judged section, for the estimate (the plan does not read changed files). */
export const AVG_SECTION_BYTES = 1500;
/** ≈ one compare call per this many judged sections when contradictions are asked for. */
const SECTIONS_PER_COMPARE = 10;

export interface PlanOptions {
    /** Per-file size cap in bytes. Default 2 MB. */
    maxFileBytes?: number;
    /**
     * *Re-review all*: every file is `changed`, whatever its hash — but `removed` still comes
     * from the real prior manifest, and the estimate still counts only files whose content
     * changed (sections whose text was judged before are re-anchored, not judged again), plus
     * one call per file owed a re-extraction.
     * A forced run cut short is forced again, not continued: *Continue* re-derives what is
     * left from content hashes.
     */
    force?: boolean;
    /**
     * Whether the run will compare near-duplicate claims, which needs a `similar` port (and a
     * judgement port). Default true. A host that will not pass `similar` MUST pass `false`:
     * otherwise the estimate counts compare calls — including the awaiting backlog a run
     * without ports keeps, up to 2000 claims — that it will never spend. (*Continue* keeps the
     * estimate of the plan it continues; it is not recomputed.)
     */
    compare?: boolean;
    /**
     * An input the host's extractors read besides the file bytes (agent-tools: a digest of the tsconfig path aliases). When it
     * differs from the key the root was last reviewed under (or one is given where none was recorded), every file is owed a
     * re-extraction, its content unchanged or not — at no estimated model calls (the judgements are re-anchored). Absent or '':
     * no key, as before keys existed.
     */
    extractorKey?: string;
    /**
     * The store to enumerate: every path it holds a key for (`KnowledgeStore.sourcePaths`, by key, no bodies) that the fresh listing does
     * not have joins `removed`, whether or not the manifest names it, so knowledge of a deleted folder or clone is retired too. Absent
     * (or a store without `sourcePaths`): `removed` is the manifest diff alone, as before.
     */
    store?: Pick<KnowledgeStore, 'sourcePaths'>;
    /** Paths valid though no file lists them (a root-level output's source, e.g. the analysis manifest's): never taken for removed. */
    keepPaths?: ReadonlySet<string>;
}

export interface PlannedFile {
    path: string;
    hash: string;
    size: number;
    pack: string;
    changed: boolean;
    /**
     * Owed a re-extraction (another extractor version, or left unfinished by an earlier run),
     * whether or not its content moved. See owedFiles.ts.
     */
    owed: boolean;
    /**
     * An asset: binary by extension and not claimed as a document by a host parser, OR a claimed document over the size cap
     * (`maxFileBytes`, see `oversized`). Counted in `files` (and in `ReviewPlan.assets`,
     * not in `byPack`), diffed by hash like any file, but never read, extracted or judged; the review writes its file node (assetFile.ts).
     */
    asset?: true;
    /** An asset only because a claimed document exceeds the size cap: its node carries `badges.oversized` so a UI can say why it has no text. */
    oversized?: true;
    /**
     * The source's own spelling of the path, when it differs from `path` (the normalized one: POSIX, NFC — an NFD name, a `\`).
     * Reads go through it (`DirectorySource.read`, `readTimeoutMs`, `hashOf`, a pool read); identity, refs and the manifest use `path`.
     */
    listedPath?: string;
}

/** `{ listedPath }` when the listing spelled the path otherwise, else nothing. */
const listedPathOf = (e: { listedPath?: string }): { listedPath?: string } => (e.listedPath !== undefined ? { listedPath: e.listedPath } : {});

export interface PlanDetail {
    plan: ReviewPlan;
    /** Every included file (changed and unchanged), sorted by path. */
    files: PlannedFile[];
    /** The manifest's prior `path → hash`. */
    prior: Map<string, string>;
    /** The extractor entry the plan was made against. */
    extractor: ExtractorState;
    /** Owed paths the manifest holds that `files` does not list (ignored, no pack, an older plan, removed). */
    carried: string[];
    /** The directory Merkle tree over `files` (PRD 41 §B2 step 4): `plan.merkleRoot` is its root. Optional so a hand-built detail stays valid. */
    merkle?: MerkleTree;
    /**
     * Bumped whenever the manifest or PlanDetail shape changes (PRD 41 §B8: a result built from a mixed generation is
     * discarded). The plan digest (`ReviewReport.digest`) includes it, so a shape change moves every scope's digest and
     * the two sides of a run delta never compare across a shape change.
     */
    planShapeVersion: number;
}

/** The ONE classification of a listed file: did its content move, is it owed, is it re-processed. */
function classify(extractor: ExtractorState, prior: ReadonlyMap<string, string>, path: string, hash: string, force = false) {
    const contentChanged = prior.get(path) !== hash;
    const owed = isOwed(extractor, path);
    return { contentChanged, owed, changed: force || contentChanged || owed };
}

export async function planReview(
    source: DirectorySource,
    manifest: IngestManifest,
    packs: KnowledgePack[],
    opts: PlanOptions = {},
): Promise<ReviewPlan> {
    return (await planDetail(source, manifest, packs, opts)).plan;
}

/**
 * The paths the store holds keys for that the fresh listing does not have and the manifest does not name (a deleted folder or clone:
 * the manifest diff never sees them). Not a stray: a listed file, a folder a listed file sits in (an area's `src:` ref names a
 * directory), a path `keepPaths` names, or anything that is not a file path of the root.
 */
async function strayPaths(
    opts: PlanOptions, rootId: string, present: ReadonlySet<string>, prior: ReadonlyMap<string, string>, budget: ReturnType<typeof cooperativeBudget>,
    gaps?: ListingReport,
): Promise<string[]> {
    if (!opts.store?.sourcePaths) return [];
    // A listing that may have missed files (a cap, an unreadable folder) proves nothing about what is gone: retire no stray.
    if (gaps?.incomplete) return [];
    const skippedUnder = (p: string): boolean => (gaps?.skippedFolders ?? []).some((g) => g.path === '' || p === g.path || p.startsWith(`${g.path}/`));
    const candidates: string[] = [];
    for (const p of await opts.store.sourcePaths({ rootId })) {
        if (budget.due()) await budget.pause();
        if (!present.has(p) && !prior.has(p) && isRootFilePath(p) && !opts.keepPaths?.has(p) && !skippedUnder(p)) candidates.push(p);
    }
    if (candidates.length === 0) return [];
    const folders = new Set<string>();
    for (const p of present) {
        if (budget.due()) await budget.pause();
        for (let cut = p.lastIndexOf('/'); cut > 0; cut = p.lastIndexOf('/', cut - 1)) {
            const dir = p.slice(0, cut);
            if (folders.has(dir)) break;
            folders.add(dir);
        }
    }
    return candidates.filter((p) => !folders.has(p));
}

export async function planDetail(
    source: DirectorySource,
    manifest: IngestManifest,
    packs: readonly KnowledgePack[],
    opts: PlanOptions = {},
): Promise<PlanDetail> {
    const maxBytes = opts.maxFileBytes ?? DEFAULT_MAX_FILE_BYTES;
    // A host may plan on its UI thread over tens of thousands of files: every long loop hands the event loop back (cooperative.ts).
    const budget = cooperativeBudget();
    const listed: Array<{ path: string; hash: string; size: number }> = [];
    for await (const entry of source.list()) {
        listed.push(entry);
        if (budget.due()) await budget.pause();
    }
    // The ONE normalization (POSIX, NFC) — so plan paths are Merkle paths — and a listing that cannot break the plan: invalid and
    // colliding paths are skipped with a reason (merkle.ts canonicalListing), never thrown. One budget across the whole plan.
    const listing = await canonicalListing(listed, { budget });
    const entries = sortBy(listing.kept, (e) => e.path);
    const listedOf = new Map(entries.filter((e) => e.listedPath !== undefined).map((e) => [e.path, e.listedPath!] as const));

    const ignoreTexts: Array<{ text: string; base: string }> = [];
    for (const { path, base } of ignoreSourcesOf(entries.map((e) => e.path))) {
        const doc = await source.read(listedOf.get(path) ?? path);
        if (doc.content.kind === 'text') ignoreTexts.push({ text: doc.content.text, base });
    }
    const ignored = ignoreMatcher(ignoreTexts);
    const composed = composePacks(packs);
    const prior = await manifestMap(manifest, filesManifestKey(source.rootId));
    // Another extractor version than the one that reviewed these files, or files an earlier run
    // left unfinished: those are owed a re-extraction. `prior` stays the real manifest (removals).
    // A file's asset-ness depends on the packs (a pdf is an asset until a host parser claims it): a change in the document types the
    // packs claim since the last run owes the files of those types a re-processing, whatever their hash (see withDocuments).
    const oversized = new Set<string>();
    const extractor: ExtractorState = {
        ...withExtractorKey(withDocuments(await loadExtractorState(manifest, source.rootId), claimedDocumentExts(composed)), opts.extractorKey),
        oversized,
    };
    const packById = new Map(packs.map((p) => [p.id, p] as const));

    const files: PlannedFile[] = [];
    const skipped: ReviewPlan['skipped'] = [...listing.skipped];
    const byPack: Record<string, number> = {};
    let assets = 0;
    let estimatedSections = 0;
    let compareSections = 0;
    for (const e of entries) {
        if (budget.due()) await budget.pause();
        if (ignored(e.path)) { skipped.push({ path: e.path, reason: 'ignored' }); continue; }
        const document = isDocumentPath(e.path) ? resolveDocument(composed, e.path) : undefined;
        // An asset is never read, so the size cap does not apply: it is planned, hashed and diffed, and costs no model call.
        // A claimed document over the cap stays an asset (as before host parsers existed): never read, no calls (owedFiles isAssetNow agrees via `oversized`).
        if (document && e.size > maxBytes) oversized.add(e.path);
        if (isAssetPath(e.path, !!document && e.size <= maxBytes)) {
            const { owed, changed } = classify(extractor, prior, e.path, e.hash, opts.force === true);
            files.push({
                path: e.path, hash: e.hash, size: e.size, pack: FALLBACK_PACK_ID, changed, owed, asset: true, ...listedPathOf(e),
                ...(document && e.size > maxBytes ? { oversized: true as const } : {}),
            });
            assets += 1;
            continue;
        }
        if (e.size > maxBytes) { skipped.push({ path: e.path, reason: 'too-large' }); continue; }
        const hit = document ?? composed.resolve(stubSource(e.path));
        if (!hit) { skipped.push({ path: e.path, reason: 'no-pack' }); continue; }
        const { contentChanged, owed, changed } = classify(extractor, prior, e.path, e.hash, opts.force === true);
        files.push({ path: e.path, hash: e.hash, size: e.size, pack: hit.pack.id, changed, owed, ...listedPathOf(e) });
        byPack[hit.pack.id] = (byPack[hit.pack.id] ?? 0) + 1;
        const spec = packById.get(hit.pack.id)?.judgement;
        if (spec && (spec.claims || spec.entities)) {
            if (contentChanged) {
                const sections = Math.max(1, Math.ceil(e.size / AVG_SECTION_BYTES));
                estimatedSections += sections;
                if (spec.contradictions) compareSections += sections;
            } else if (owed) {
                // An unchanged file costs what it is owed — and the claims of those sections reach the compare phase too.
                const calls = owedCalls(extractor, e.path);
                estimatedSections += calls;
                if (spec.contradictions) compareSections += calls;
            }
        }
    }

    const present = new Set(entries.map((e) => e.path));
    const gone = new Set([...prior.keys()].filter((p) => !present.has(p)));
    for (const p of await strayPaths(opts, source.rootId, present, prior, budget, source.listingReport?.())) gone.add(p);
    const removed = [...gone].sort(compareStr);
    const changed = files.filter((f) => f.changed).map((f) => f.path);
    // The compare phase: this run's claims, plus those a run without ports left awaiting for the first run that has them.
    const compares = opts.compare !== false && packs.some((p) => p.judgement?.contradictions);
    const awaiting = compares ? (await manifestMap(manifest, compareManifestKey(source.rootId))).size : 0;
    const compareCalls = compares ? Math.ceil((compareSections + awaiting) / SECTIONS_PER_COMPARE) : 0;
    const sortedByPack = Object.fromEntries(Object.keys(byPack).sort(compareStr).map((k) => [k, byPack[k]!]));
    if (budget.due()) await budget.pause();
    const merkle = await merkleTree(files, { budget });
    const planShapeVersion = 2; // 2 (2026-11-14, PRD 41 B2): the plan gained the stat-manifest identity; bump on any PlanDetail/manifest-shape change
    return {
        plan: {
            rootId: source.rootId,
            files: files.length,
            byPack: sortedByPack,
            assets,
            unchanged: files.length - changed.length,
            changed,
            removed,
            skipped,
            estimatedModelCalls: estimatedSections + compareCalls,
            merkleRoot: merkle.root,
        },
        files,
        prior,
        extractor,
        carried: carriedOwed(extractor, prior, files.map((f) => f.path)),
        merkle,
        planShapeVersion,
    };
}

/**
 * *Continue*: the confirmed plan without a re-walk. Only `changed` is re-read — against the
 * manifest and owed list as the last run left them — so files finished since are not reviewed
 * again, and files it left owed (an upgrade cut short, a failed read) are picked up.
 * `extractorKey` is the key this run extracts under (`PlanOptions.extractorKey`; `''` = no key). A host must pass a FRESHLY
 * computed key: the default, the plan's, is stale when the extractor inputs changed since the plan was made.
 */
export async function refreshPlan(detail: PlanDetail, manifest: IngestManifest, extractorKey = detail.extractor.extractorKeyNow): Promise<PlanDetail> {
    const prior = await manifestMap(manifest, filesManifestKey(detail.plan.rootId));
    const extractor: ExtractorState = {
        ...withExtractorKey(withDocuments(await loadExtractorState(manifest, detail.plan.rootId), detail.extractor.documentsNow), extractorKey),
        ...(detail.extractor.oversized ? { oversized: detail.extractor.oversized } : {}),
    };
    const files = detail.files.map((f) => {
        const { owed, changed } = classify(extractor, prior, f.path, f.hash);
        return { ...f, changed, owed };
    });
    const changed = files.filter((f) => f.changed).map((f) => f.path);
    // A removed path the manifest named is retired once it leaves the manifest; one it never named (a stray the store held, see
    // `strayPaths`) stays until a review retires it.
    const removed = detail.plan.removed.filter((p) => prior.has(p) || !detail.prior.has(p));
    return {
        plan: { ...detail.plan, unchanged: files.length - changed.length, changed, removed },
        files,
        prior,
        extractor,
        carried: carriedOwed(extractor, prior, files.map((f) => f.path)),
        ...(detail.merkle ? { merkle: detail.merkle } : {}),
        // *Continue* is the same manifest generation: the shape of what it continues is the shape it had.
        planShapeVersion: detail.planShapeVersion,
    };
}
