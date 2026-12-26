/**
 * The knowledge index contract — a deterministic, LEANN-style index over knowledge-graph
 * cards (design: Builderforce.ai/docs/design/deterministic-knowledge-index.md).
 *
 * Every result is a pure function of `(digest, query, opts)`: one total order
 * (`compareHits`), an insertion-order-free graph, integer (int8) traversal similarity.
 */

import type { CooperativeBudget } from '../../knowledge/cooperative.js';

/** One card. `id` is stable (a knowledge-graph NodeRef); `hash` defaults to a hash of `text`. */
export interface IndexDoc {
    id: string;
    text: string;
    /** Exact-match keys (path, basename, symbol, heading slug, entity name) — case-folded on insert. */
    keys?: string[];
    hash?: string;
}

/** How a search fuses the vector list with the lexical one (reciprocal rank fusion). */
export interface DenseRanking {
    /** The RRF constant, in place of `IndexParams.rrfK`. */
    rrfK: number;
    /** The vector list's weight; the lexical list's is 1. */
    vectorWeight: number;
}

/** The embedder seam. Vectors from two fingerprints are never compared. */
export interface EmbedderPort {
    /** model id + version + dims. */
    fingerprint: string;
    dims: number;
    /** The model's own fusion values, used when its vectors take part in a search. Fixed per fingerprint. Absent ⇒ the index's `rrfK`, weight 1. */
    ranking?: DenseRanking;
    /**
     * One vector per text, in order. They are the index's to keep: it holds a unit vector as it is, without a copy, so do not
     * write to a returned array again or hand out a buffer that the next call fills.
     */
    embed(texts: string[]): Promise<Float32Array[]>;
}

export type IndexTier = 'exact' | 'lexical' | 'dense';

export interface IndexHit {
    id: string;
    score: number;
    tier: IndexTier;
}

/** Neighbours of a node, supplied by the knowledge graph for recall expansion. */
export interface GraphNeighbours {
    neighbours(id: string, edgeKinds?: readonly string[]): ReadonlyArray<{ id: string; kind: string; weight: number }>;
}

export interface IndexParams {
    /** HNSW max neighbours for hubs (non-hubs keep m/2 after pruning). Default 16. */
    m: number;
    efConstruction: number;
    efSearch: number;
    /** Share of nodes (by in-degree) that keep full degree. Default 0.02. */
    hubShare: number;
    /** Dense candidates = k * rerankFactor, recomputed in float and reranked. Default 4. */
    rerankFactor: number;
    /** Drop int8 codes of non-hub nodes and recompute on the search path. Graph mode only; ignored in exact mode. Default false. */
    lean: boolean;
    /** RRF constant. Default 60. */
    rrfK: number;
    /**
     * Below this many cards, `compact()` builds no graph: the dense tier is an exact
     * integer scan over every int8 code (no construction cost, trivially deterministic).
     * At or above it, the HNSW graph is built. 0 always builds the graph. A u32
     * (it is serialized and hashed as one). Default 200000: at 2,560 dims a graph costs tens of milliseconds of
     * building per card against about 12 microseconds of scanning per card and query, so it pays only after thousands of
     * queries per compaction. The threshold bounds the latency of one scan. Measured: the graph's build and search up to
     * 5,000 cards, the scan up to 80,000 (about 1 s). Every figure for a graph above 5,000 cards, and for a scan above
     * 80,000, is a projection of these. A search without a `budget` runs the scan in one block. An index stored with the
     * earlier default (20000) takes this one at its next compaction; one created with 20000 by this version or later keeps it.
     */
    exactBelow: number;
}

/** How the compacted codes are searched: an exact int8 scan, or the HNSW graph. */
export type IndexMode = 'exact' | 'graph';

export interface SimilarPair {
    a: string;
    b: string;
    similarity: number;
}

/** A card as the index holds it, without its text (`KnowledgeIndex.entry`). */
export interface KnowledgeIndexEntry {
    hash: string;
    keys: readonly string[];
}

/** An undo record taken by `KnowledgeIndex.journal`: opaque, except which ids it covers. */
export interface KnowledgeIndexJournal {
    readonly ids: readonly string[];
}

export interface KnowledgeIndex {
    /** Inserts or replaces; skips docs whose hash is unchanged. */
    upsert(docs: IndexDoc[]): Promise<void>;
    remove(ids: string[]): void;
    /**
     * Cascade: exact → lexical → dense (when an embedder of the stored fingerprint is present) → RRF → compareHits.
     * `budget` pauses its long loops when it is due; the result is the same. A package from before 2026.10.113 ignores it.
     */
    search(q: string, opts?: { k?: number; tiers?: IndexTier[]; budget?: CooperativeBudget }): Promise<IndexHit[]>;
    /** Adds graph neighbours (score × weight × 0.5 per hop), re-ordered by compareHits. */
    expand(hits: IndexHit[], graph: GraphNeighbours, opts?: { hops?: 1 | 2; edgeKinds?: string[] }): IndexHit[];
    /** Deterministic near-duplicate pairs over int8 codes; `idPrefix` filters (e.g. `src:`). */
    similarPairs(opts: { minSimilarity: number; maxPairs: number; idPrefix?: string }): SimilarPair[];
    /**
     * Canonical rebuild (ids sorted) — the same doc set + fingerprint ⇒ the same bytes. With a `budget` it pauses whenever that
     * is due, so a large index does not hold the caller's thread; the bytes are the same. The caller keeps writes and
     * other compactions out until it resolves. A package from before 2026.10.113 ignores the budget.
     */
    compact(budget?: CooperativeBudget): Promise<void>;
    /** sha-256 hex over the canonical state. */
    digest(): string;
    /** Tiers available right now (dense only with a matching embedder). */
    tiers(): IndexTier[];
    /** Whether a doc with this id is indexed. */
    has(id: string): boolean;
    /** The indexed doc ids (sorted), those starting with `prefix` when given. Ids only, never a doc's text. Optional: an index without it is still a KnowledgeIndex (a caller falls back to the ids it knows and reports). */
    ids?(prefix?: string): string[];
    /**
     * What the index holds of a card, never its text: its stored text hash and its canonical keys (`canonicalIndexKeys`:
     * folded, unique, sorted). Undefined for an id it does not hold. A pure read. A host compares a card it is about to write
     * against it (an unchanged hash and keys change nothing), including after a load from disk. Optional, like `ids`.
     */
    entry?(id: string): KnowledgeIndexEntry | undefined;
    /**
     * An undo record of `ids`: what the index holds of each right now (its whole card, vector included), or that it holds
     * nothing. Costs one reference per id, never a copy of the index. Pass it to `restore` to undo every `upsert` and `remove`
     * of those ids made since. Optional, like `ids`.
     */
    journal?(ids: Iterable<string>): KnowledgeIndexJournal;
    /**
     * Puts every id of `journal` back as it was when journaled: a card it held is put back exactly (text, hash, keys, vector),
     * a card it did not hold is removed. The digest and every search are then those of that moment, for those ids. A journal
     * from another index throws. Precondition: no `compact()` between `journal` and `restore`. A compaction rebuilds the
     * coded snapshot and clears pending vectors, so the journaled cards could not be put back exactly: `restore` then throws
     * and changes nothing. Optional, like `journal`.
     */
    restore?(journal: KnowledgeIndexJournal): void;
    size(): number;
    serialize(): Uint8Array;
}
