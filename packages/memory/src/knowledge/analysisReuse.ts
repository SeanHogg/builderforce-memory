/**
 * knowledge/analysisReuse.ts — an unchanged tree is not analysed again (AE-G077 Phase 3).
 *
 * The analyzers' output is a function of the planned listing (its Merkle root: every path and content hash), the layer registry the
 * packs carry, the extractor key and what the host measures with (tool versions). A review that finishes its analyzers cleanly stamps
 * that identity in the manifest ({@link analysedManifestKey}); the next review with nothing changed, nothing removed and the same
 * identity calls no analyzer and writes no extract — the analyzers' outputs are still in the store, named by the analysis manifest.
 * The stamp lives in the manifest, so it survives a host restart, and it needs no git.
 */

import type { IngestManifest } from '../ingest/types.js';
import { sha256Hex } from '../retrieval/knowledge-index/sha256.js';
import type { ReviewContext } from './reviewContext.js';
import { canonicalJson, compareStr } from './refs.js';

/** The engine's analysis revision: bump it when the analysis pipeline itself (not a pack's analyzer) changes what it stores. */
const ANALYZER_IMPL_VERSION = '1';

/** Manifest entry holding the identity the root's analyzers last finished cleanly under (one entry: `id` 'stamp', `hash` the identity). */
export const analysedManifestKey = (rootId: string): string => `knowledge:${rootId}:analysed`;
const STAMP_ID = 'stamp';

/**
 * The identity the analyzers of this run would run under; undefined when the run cannot be identified (a plan without a Merkle root,
 * a forced or sliced run, a pack set with no analyzers): such a run always analyses.
 */
export function analysisIdentity(c: ReviewContext): string | undefined {
    const { args, detail } = c;
    const root = detail.plan.merkleRoot;
    // Fails closed: with no `measured` the tool versions are unknown, so nothing says the analyzers' output would be the same.
    if (!root || args.force || args.only || !args.measured || !args.packs.some((p) => p.analyzers)) return undefined;
    return sha256Hex(canonicalJson({
        root, packs: c.packIds, shape: detail.planShapeVersion ?? 1, extractorKey: detail.extractor.extractorKeyNow ?? '',
        layers: args.packs.map((p) => p.partitions ?? null), measured: args.measured,
        analyzers: args.packs.filter((p) => p.analyzers).map((p) => [p.id, p.analyzerVersion ?? `${p.id}@${ANALYZER_IMPL_VERSION}`]).sort((a, b) => compareStr(a[0]!, b[0]!)),
    }));
}

/** Whether the stamped identity is this run's AND the tree did not move (no file to work on, none removed). */
export async function analysisReusable(c: ReviewContext, identity: string | undefined): Promise<boolean> {
    if (!identity || c.work.length > 0 || c.detail.plan.removed.length > 0) return false;
    const stamped = (await c.args.manifest.get(analysedManifestKey(c.rootId)))?.find((e) => e.id === STAMP_ID);
    return stamped?.hash === identity;
}

/** Records (or, with `undefined`, clears) the identity the analyzers finished under. Called once the run's outputs are durable. */
export async function saveAnalysisStamp(manifest: IngestManifest, rootId: string, identity: string | undefined): Promise<void> {
    await manifest.set(analysedManifestKey(rootId), identity ? [{ id: STAMP_ID, hash: identity }] : []);
}
