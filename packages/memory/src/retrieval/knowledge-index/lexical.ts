/**
 * lexical.ts — the knowledge index's BM25 tier, as an incremental inverted index.
 *
 * `bm25Search` rebuilds its term table per call, which is right for a bounded
 * candidate set and wrong for 50k cards queried on every prompt. This keeps the
 * postings across upserts and scores with the SAME Okapi core (`bm25Idf`,
 * `bm25LengthNorm`, `bm25TermScore`) — the formula is not restated here.
 */

import type { CooperativeBudget } from '../../knowledge/cooperative.js';
import { bm25Idf, bm25LengthNorm, bm25TermScore } from '../bm25.js';
import { BinaryHeap } from '../dense/binaryHeap.js';
import { compareHits, quantizeScore } from '../order.js';
import { codeTokenize } from './tokenize.js';

export interface LexicalHit {
    id: string;
    score: number;
}

export interface LexicalIndexOptions {
    /** Splits text into terms, for documents and queries alike. Default: the code-aware {@link codeTokenize}. */
    tokenize?: (text: string) => string[];
}

interface LexicalDoc {
    id: string;
    terms: string[];
    len: number;
    /** Scratch space used only during the synchronous scoring pass. */
    score: number;
}

export class LexicalIndex {
    /** Direct references avoid looking up the document again for each posting. */
    private readonly _postings = new Map<string, Map<LexicalDoc, number>>();
    /** doc id → its distinct terms and token count. */
    private readonly _docs = new Map<string, LexicalDoc>();
    private readonly _tokenize: (text: string) => string[];
    /**
     * Documents accepted by `set` but not yet tokenized, in arrival order. Tokenizing is the
     * expensive part of loading a persisted index, so it waits for the first query that needs
     * postings; once built the index is updated incrementally as before.
     */
    private readonly _pending = new Map<string, string>();
    private _totalLen = 0;

    constructor(options: LexicalIndexOptions = {}) {
        this._tokenize = options.tokenize ?? codeTokenize;
    }

    get size(): number {
        return this._docs.size + this._pending.size;
    }

    /** Indexes (or re-indexes) one document; its tokens are built on the next search. */
    set(id: string, text: string): void {
        this.delete(id);
        this._pending.set(id, text);
    }

    /** Tokenizes every pending document into the postings. Idempotent. */
    private _flush(): void {
        if (this._pending.size === 0) return;
        // Drop each entry only once it is indexed, so a throwing tokenizer loses no other document.
        for (const [id, text] of this._pending) {
            this._add(id, text);
            this._pending.delete(id);
        }
    }

    /** Builds what {@link search} would otherwise build in one block, pausing between two documents when the budget is due. */
    async build(budget: CooperativeBudget): Promise<void> {
        for (const [id, text] of this._pending) {
            this._add(id, text);
            this._pending.delete(id);
            if (budget.due()) await budget.pause();
        }
    }

    private _add(id: string, text: string): void {
        const tokens = this._tokenize(text);
        const tf = new Map<string, number>();
        for (const t of tokens) tf.set(t, (tf.get(t) ?? 0) + 1);
        const doc = { id, terms: [...tf.keys()], len: tokens.length, score: 0 };
        for (const [term, f] of tf) {
            let posting = this._postings.get(term);
            if (!posting) this._postings.set(term, (posting = new Map()));
            posting.set(doc, f);
        }
        this._docs.set(id, doc);
        this._totalLen += tokens.length;
    }

    delete(id: string): void {
        this._pending.delete(id);
        const doc = this._docs.get(id);
        if (!doc) return;
        for (const term of doc.terms) {
            const posting = this._postings.get(term);
            posting?.delete(doc);
            if (posting && posting.size === 0) this._postings.delete(term);
        }
        this._totalLen -= doc.len;
        this._docs.delete(id);
    }

    /** BM25 hits for `query`, best first ({@link compareHits}), at most `limit` (every positive-scoring doc when omitted). */
    search(query: string, limit?: number): LexicalHit[] {
        this._flush();
        const n = this._docs.size;
        if (n === 0 || (limit !== undefined && limit <= 0)) return [];
        const terms = [...new Set(this._tokenize(query))].sort();
        const avgdl = this._totalLen / n || 1;
        const matched: LexicalDoc[] = [];
        // Terms in sorted order, so each doc's sum is accumulated in the same order everywhere.
        for (const term of terms) {
            const posting = this._postings.get(term);
            if (!posting) continue;
            const idf = bm25Idf(n, posting.size);
            let lastLength = -1, norm = 0;
            for (const [doc, f] of posting) {
                if (doc.len !== lastLength) {
                    lastLength = doc.len;
                    norm = bm25LengthNorm(doc.len, avgdl);
                }
                // BM25 contributions are positive, so zero means first match.
                if (doc.score === 0) matched.push(doc);
                doc.score += bm25TermScore(f, idf, norm);
            }
        }
        if (limit !== undefined && limit >= 1 && limit < matched.length) {
            return bestHits(matched, Math.floor(limit));
        }
        const hits = matched.map(doc => {
            const hit = { id: doc.id, score: doc.score };
            doc.score = 0;
            return hit;
        });
        hits.sort(compareHits);
        return limit === undefined ? hits : hits.slice(0, limit);
    }
}

/** Retain only the requested hits. Equal-length documents often have identical scores. */
function bestHits(matched: LexicalDoc[], limit: number): LexicalHit[] {
    const top = new BinaryHeap<LexicalHit & { bucket: number }>((a, b) =>
        a.bucket < b.bucket || (a.bucket === b.bucket && a.id > b.id));
    let lastScore = 0, bucket = 0;
    for (const doc of matched) {
        const { id, score } = doc;
        doc.score = 0;
        if (score !== lastScore) {
            lastScore = score;
            bucket = quantizeScore(score);
        }
        if (top.size === limit) {
            const worst = top.peek()!;
            if (bucket < worst.bucket || (bucket === worst.bucket && id >= worst.id)) continue;
            top.pop();
        }
        top.push({ id, score, bucket });
    }
    return top.toArray().sort(compareHits).map(({ id, score }) => ({ id, score }));
}
