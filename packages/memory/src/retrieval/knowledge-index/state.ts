/**
 * state.ts — the knowledge index's in-memory state, shared by the cascade,
 * compaction, digest and serializer. Everything a result depends on lives here,
 * so `digest()` can name it and `serialize()` can carry it.
 */

import type { EmbedderPort, IndexMode, IndexParams, IndexTier } from './types.js';
import type { CsrGraph } from './csr.js';
import { LexicalIndex } from './lexical.js';
import { isFingerprintCurrent } from './fingerprint.js';
import { foldKey } from './tokenize.js';

/** The `exactBelow` default of 2026.10.30 to 2026.10.112, which every index written with the defaults of its day carries. */
export const EARLIER_EXACT_BELOW = 20_000;

export const DEFAULT_INDEX_PARAMS: Readonly<IndexParams> = Object.freeze({
    m: 16,
    efConstruction: 200,
    efSearch: 64,
    hubShare: 0.02,
    rerankFactor: 4,
    lean: false,
    rrfK: 60,
    exactBelow: 200_000,
});

/**
 * The params the next compaction works under. A stored index carries the defaults it was created with, so without this an
 * index from before {@link EARLIER_EXACT_BELOW} was raised would keep building a graph that takes hours. A caller that chose
 * exactly the old default keeps it ({@link IndexState.keepsEarlierExactBelow}).
 */
export function currentParams({ params, keepsEarlierExactBelow }: IndexState): IndexParams {
    return params.exactBelow === EARLIER_EXACT_BELOW && !keepsEarlierExactBelow ? { ...params, exactBelow: DEFAULT_INDEX_PARAMS.exactBelow } : params;
}

/** One live card. `vec` is its unit float embedding while it is not yet in the graph. */
export interface DocEntry {
    id: string;
    text: string;
    /** Case-folded, de-duplicated, sorted. */
    keys: string[];
    hash: string;
    vec?: Float32Array;
}

/** The canonical, id-ordered snapshot written by `compact()`. Node index = rank of its id. */
export interface Compacted {
    /** `exact`: no graph (empty `graph`, zero `hubs`, every code kept); `graph`: HNSW over the codes. */
    mode: IndexMode;
    ids: string[];
    /** The doc hash each node was coded from; a node whose doc changed is stale. */
    hashes: string[];
    /** int8 codes by node; `undefined` where lean mode dropped a non-hub's code. */
    codes: Array<Int8Array | undefined>;
    /** 1 for a hub (top `hubShare` by in-degree). */
    hubs: Uint8Array;
    graph: CsrGraph;
    nodeOf: Map<string, number>;
}

export interface IndexState {
    params: IndexParams;
    /** The caller asked for exactly {@link EARLIER_EXACT_BELOW}, so it is no leftover default. Stored with the index. */
    keepsEarlierExactBelow: boolean;
    /** Fingerprint of every stored vector and code; '' when none was ever embedded. */
    fingerprint: string;
    dims: number;
    /** The int8 scale, fixed at the first compaction; 0 until then. */
    scale: number;
    docs: Map<string, DocEntry>;
    /** Live entries holding a float vector. Rebuilt from the snapshot on load. */
    pending: Set<DocEntry>;
    /** Folded key → ids. */
    keys: Map<string, Set<string>>;
    lexical: LexicalIndex;
    compacted: Compacted | null;
    /** An exact scan verified that every live document matches this snapshot. Never serialized. */
    verifiedExact?: Compacted;
}

export function createState(params: Partial<IndexParams> | undefined, embedder?: EmbedderPort): IndexState {
    return {
        params: { ...DEFAULT_INDEX_PARAMS, ...params },
        // It is not the default any more, so only a caller can have asked for it. (A loaded index says so itself.)
        keepsEarlierExactBelow: params?.exactBelow === EARLIER_EXACT_BELOW,
        fingerprint: embedder?.fingerprint ?? '',
        dims: embedder?.dims ?? 0,
        scale: 0,
        docs: new Map(),
        pending: new Set(),
        keys: new Map(),
        lexical: new LexicalIndex(),
        compacted: null,
    };
}

/** Folded, unique, sorted keys. */
export function canonicalKeys(keys: readonly string[] | undefined): string[] {
    return [...new Set((keys ?? []).map(foldKey).filter(Boolean))].sort();
}

/** Adds (`on`) or removes a doc's keys from the exact-match map. */
export function indexKeys(state: IndexState, doc: DocEntry, on: boolean): void {
    for (const key of doc.keys) {
        let ids = state.keys.get(key);
        if (on) {
            if (!ids) state.keys.set(key, (ids = new Set()));
            ids.add(doc.id);
        } else if (ids) {
            ids.delete(doc.id);
            if (ids.size === 0) state.keys.delete(key);
        }
    }
}

/**
 * Whether card `id` is live as snapshot `c` coded it at `node`. A search that pauses asks this of the snapshot it started
 * with: {@link graphNode} answers from the current one, whose node numbers a compaction may have changed meanwhile.
 */
export function isLiveNode(state: IndexState, c: Compacted, node: number): boolean {
    return state.docs.get(c.ids[node]!)?.hash === c.hashes[node];
}

/** The node index of `id` when its doc is live in the current snapshot at the coded hash, else -1. */
export function graphNode(state: IndexState, id: string): number {
    const c = state.compacted;
    if (!c) return -1;
    const node = c.nodeOf.get(id);
    if (node === undefined) return -1;
    return isLiveNode(state, c, node) ? node : -1;
}

/** The search mode a compaction of `size` cards uses under `params`. */
export function modeFor(params: IndexParams, size: number): IndexMode {
    return size < params.exactBelow ? 'exact' : 'graph';
}

/**
 * Moves the lexical terms `from` has built to `to`, so an index that replaces another over the same cards does not build
 * them again. Cards the two do not share are taken out or left to be built. `from` keeps its cards and builds its terms
 * again if it is ever searched.
 */
export function moveTerms(from: IndexState, to: IndexState): void {
    const terms = from.lexical;
    from.lexical = new LexicalIndex();
    for (const [id, doc] of from.docs) {
        from.lexical.set(id, doc.text);
        if (!to.docs.has(id)) terms.delete(id);
    }
    for (const [id, doc] of to.docs) if (from.docs.get(id)?.text !== doc.text) terms.set(id, doc.text);
    to.lexical = terms;
}

/** Whether `embedder` may produce vectors comparable with the stored ones. */
export function denseReady(state: IndexState, embedder: EmbedderPort | undefined): embedder is EmbedderPort {
    return !!embedder && isFingerprintCurrent(state.fingerprint, embedder.fingerprint) && embedder.dims === state.dims;
}

/** The tiers a search can run right now. */
export function availableTiers(state: IndexState, embedder: EmbedderPort | undefined): IndexTier[] {
    return denseReady(state, embedder) ? ['exact', 'lexical', 'dense'] : ['exact', 'lexical'];
}
