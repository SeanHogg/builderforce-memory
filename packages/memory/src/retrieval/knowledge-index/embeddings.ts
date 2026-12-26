/**
 * embeddings.ts — the index's recompute path: card text → unit float vector,
 * through a bounded LRU keyed by the card's content hash.
 *
 * LEANN's point is that most vectors need not be stored: the dense tier
 * recomputes float vectors only for the handful of candidates it reranks, and
 * lean mode recomputes the codes it dropped. Keying by hash means an unchanged
 * card is never re-embedded while it stays warm, and a changed one never serves
 * a stale vector.
 */

import type { CooperativeBudget } from '../../knowledge/cooperative.js';
import type { EmbedderPort } from './types.js';
import { toUnit, unitView } from './quantize.js';

/** Default number of vectors held. */
export const EMBEDDING_CACHE_MAX = 8192;
/** Texts per `embed` call. */
export const EMBED_BATCH = 256;

export interface Embeddable {
    hash: string;
    text: string;
}

export class EmbeddingCache {
    private readonly _lru = new Map<string, Float32Array>();

    constructor(
        private readonly _embedder: EmbedderPort,
        private readonly _max: number = EMBEDDING_CACHE_MAX,
    ) {}

    /**
     * Unit vectors for `items`, in order. Misses are embedded in batches of {@link EMBED_BATCH}, and every batch is asked for
     * before a short answer is refused: a host that only collects an index's texts relies on it.
     *
     * `bulk`: many vectors that are only read (a compaction). It pauses by the budget, and a vector that is already unit is
     * the embedder's own array instead of a copy, so an embedder that keeps its vectors does not double their memory.
     */
    async vectors(items: readonly Embeddable[], bulk?: { budget?: CooperativeBudget }): Promise<Float32Array[]> {
        const unit = bulk ? unitView : toUnit;
        const out: Array<Float32Array | undefined> = items.map((it) => this._touch(it.hash));
        const missing: number[] = [];
        const seen = new Set<string>();
        items.forEach((it, i) => {
            if (out[i] || seen.has(it.hash)) return;
            seen.add(it.hash);
            missing.push(i);
        });
        if (missing.length === 0) return out as Float32Array[];
        const fresh = new Map<string, Float32Array>();
        for (let start = 0; start < missing.length; start += EMBED_BATCH) {
            const batch = missing.slice(start, start + EMBED_BATCH).map((i) => items[i]!);
            const raw = await this._embedder.embed(batch.map((it) => it.text));
            for (let j = 0; j < Math.min(raw.length, batch.length); j++) {
                fresh.set(batch[j]!.hash, unit(raw[j]!));
                if (bulk?.budget?.due()) await bulk.budget.pause();
            }
        }
        if (fresh.size < missing.length) throw new Error('knowledge-index: embedder returned fewer vectors than texts');
        items.forEach((it, i) => { out[i] ??= fresh.get(it.hash); });
        // The last ones stay warm, as many as the cache holds.
        for (const [hash, vec] of fresh) this._put(hash, vec);
        return out as Float32Array[];
    }

    /** A query (not a card) vector: not cached, the query space is unbounded. */
    async query(text: string): Promise<Float32Array> {
        const [vec] = await this._embedder.embed([text]);
        if (!vec) throw new Error('knowledge-index: embedder returned no vector for the query');
        return toUnit(vec);
    }

    private _touch(hash: string): Float32Array | undefined {
        const hit = this._lru.get(hash);
        if (hit) {
            this._lru.delete(hash);
            this._lru.set(hash, hit);
        }
        return hit;
    }

    private _put(hash: string, vec: Float32Array): void {
        this._lru.delete(hash);
        this._lru.set(hash, vec);
        while (this._lru.size > this._max) {
            const oldest = this._lru.keys().next().value as string;
            this._lru.delete(oldest);
        }
    }
}
