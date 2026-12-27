/**
 * compact.ts — the canonical rebuild.
 *
 * Every live card, in id order, is coded (an unchanged node keeps its code; a new
 * or changed card is quantized from its float vector) and the graph is rebuilt
 * from those codes. Since levels come from id hashes, inserts are id-ordered and
 * every tie breaks on id, the same card set and fingerprint give the same bytes
 * whatever order the upserts arrived in.
 *
 * Below `params.exactBelow` cards no graph is built at all (exact mode): the codes
 * are kept whole (`lean` is ignored, it only saves anything with a graph to walk)
 * and the dense tier scans them exactly. At or above it, the HNSW graph is built.
 *
 * The int8 scale is fitted at the first compaction and fixed after it. An embedder
 * whose fingerprint differs from the stored one is never mixed in: compaction
 * drops every stored vector and code and re-embeds all cards under it.
 *
 * With a budget every step pauses when it is due, down to one card at a time. The
 * new snapshot is published at the end, in one step; the bytes are the same with and
 * without a budget. The lexical terms are not built here: while a rebuilt index
 * waits to replace the live one, both would hold a full set (`takeTermsFrom`).
 *
 * `changed` is told in the same step as each change, so a cooperative read never goes on over a half-seen one.
 */

import { compareIds } from '../order.js';
import type { CooperativeBudget } from '../../knowledge/cooperative.js';
import type { EmbedderPort } from './types.js';
import { currentParams, graphNode, modeFor, type DocEntry, type IndexState } from './state.js';
import type { EmbeddingCache } from './embeddings.js';
import { maxMagnitude, quantize, scaleFor } from './quantize.js';
import { buildGraph, EMPTY_GRAPH } from './csr.js';
import { isFingerprintCurrent } from './fingerprint.js';

/** The code of every one of `docs` and the scale it is at: a stored code where the card is unchanged, else quantized from its vector. */
async function codeDocs(
    state: IndexState,
    docs: readonly DocEntry[],
    cache: EmbeddingCache,
    budget: CooperativeBudget | undefined,
): Promise<{ codes: Int8Array[]; scale: number }> {
    const old = state.compacted;
    // Read with the codes it belongs to: another compaction may publish its own during the waits.
    const codedAt = state.scale;
    const codes = docs.map((d) => {
        const node = graphNode(state, d.id);
        return node >= 0 && codedAt > 0 ? old!.codes[node] : undefined;
    });
    // Dropped one by one below, as each card is coded.
    const floats: Array<Float32Array | undefined> = docs.map((d, i) => (codes[i] ? undefined : d.vec));
    const missing = docs.map((_, i) => i).filter((i) => !codes[i] && !floats[i]);
    const made = await cache.vectors(missing.map((i) => docs[i]!), budget ? { budget } : {});
    missing.forEach((i, j) => { floats[i] = made[j]; });
    made.length = 0;

    let scale = codedAt || state.scale;
    if (scale === 0) {
        let maxAbs = 0;
        for (const vec of floats) {
            maxAbs = maxMagnitude(vec!, maxAbs);
            if (budget?.due()) await budget.pause();
        }
        scale = scaleFor(maxAbs);
    }
    for (let i = 0; i < docs.length; i++) {
        codes[i] ??= quantize(floats[i]!, scale);
        floats[i] = undefined;
        if (budget?.due()) await budget.pause();
    }
    return { codes: codes as Int8Array[], scale };
}

export async function compactState(
    state: IndexState,
    embedder: EmbedderPort | undefined,
    cache: EmbeddingCache | undefined,
    changed: () => void,
    budget?: CooperativeBudget,
): Promise<void> {
    changed();
    // Nothing to code with: exact and lexical need no compaction, and a stored
    // graph of another fingerprint is kept for an embedder that matches it.
    if (!embedder || !cache) return;
    if (!isFingerprintCurrent(state.fingerprint, embedder.fingerprint) || embedder.dims !== state.dims) {
        state.fingerprint = embedder.fingerprint;
        state.dims = embedder.dims;
        state.scale = 0;
        state.compacted = null;
        for (const doc of state.pending) doc.vec = undefined;
        state.pending.clear();
    }

    const ids = [...state.docs.keys()].sort(compareIds);
    const docs = ids.map((id) => state.docs.get(id)!);
    if (docs.length === 0) {
        state.compacted = null;
        return;
    }

    const { codes, scale } = await codeDocs(state, docs, cache, budget);
    const params = currentParams(state);
    const mode = modeFor(params, ids.length);
    const { graph, hubs } = mode === 'graph'
        ? await buildGraph(ids, codes, params, budget)
        : { graph: EMPTY_GRAPH, hubs: new Uint8Array(ids.length) };

    state.params = params;
    state.scale = scale;
    state.compacted = {
        mode,
        ids,
        hashes: docs.map((d) => d.hash),
        codes: mode === 'graph' && params.lean ? codes.map((code, i) => (hubs[i] ? code : undefined)) : codes,
        hubs,
        graph,
        nodeOf: new Map(ids.map((id, i) => [id, i])),
    };
    for (const doc of docs) {
        doc.vec = undefined;
        state.pending.delete(doc);
    }
    changed();
}
