/**
 * knowledge-memory/catalog.ts — the in-memory model of the knowledge layer: the stored
 * documents, a chunk → document lookup, the BM25 inverted index and the dense vector index.
 *
 * The two indexes are derived state, never persisted: they are rebuilt from the persisted
 * documents (and their fingerprint-checked vectors) on `load()`, so a stale vector can never
 * reach them. The catalog keeps them in step with the documents; it does not rank.
 */

import { LexicalIndex } from '../retrieval/knowledge-index/lexical.js';
import { createDenseIndex, type DenseIndexOptions } from '../retrieval/dense/denseIndex.js';
import type { VectorIndex } from '../retrieval/dense/vectorIndex.js';
import { tokenize } from '../similarity/index.js';
import type { SourceReference, StoredChunk, StoredKnowledgeDoc } from './types.js';

export class KnowledgeCatalog {
    private readonly _docs = new Map<string, StoredKnowledgeDoc>();
    private readonly _chunks = new Map<string, { doc: StoredKnowledgeDoc; chunk: StoredChunk }>();
    readonly lexical = new LexicalIndex({ tokenize });
    readonly dense: VectorIndex;

    constructor(dimensions: number, options: DenseIndexOptions) {
        this.dense = createDenseIndex(dimensions, options);
    }

    get documentCount(): number { return this._docs.size; }
    get chunkCount(): number { return this._chunks.size; }

    doc(id: string): StoredKnowledgeDoc | undefined { return this._docs.get(id); }
    docs(): IterableIterator<StoredKnowledgeDoc> { return this._docs.values(); }
    chunk(chunkId: string): { doc: StoredKnowledgeDoc; chunk: StoredChunk } {
        return this._chunks.get(chunkId)!;
    }

    index(doc: StoredKnowledgeDoc): void {
        this._docs.set(doc.id, doc);
        for (const c of doc.chunks) {
            this._chunks.set(c.id, { doc, chunk: c });
            this.lexical.set(c.id, doc.title ? `${doc.title}\n${c.text}` : c.text);
            this.dense.add(c.id, c.vector);
        }
    }

    unindex(id: string): void {
        const doc = this._docs.get(id);
        if (!doc) return;
        for (const c of doc.chunks) {
            this._chunks.delete(c.id);
            this.lexical.delete(c.id);
            this.dense.remove(c.id);
        }
        this._docs.delete(id);
    }

    totalChunkTokens(): number {
        let total = 0;
        for (const { chunk } of this._chunks.values()) total += chunk.tokens;
        return total;
    }
}

/** The citation of one chunk — carried by every hit. */
export function referenceOf(doc: StoredKnowledgeDoc, c: StoredChunk): SourceReference {
    return {
        sourceId: doc.id,
        version: doc.version,
        contentHash: doc.contentHash,
        chunkId: c.id,
        chunkIndex: c.index,
        start: c.start,
        kind: doc.kind,
        ...(doc.title !== undefined ? { title: doc.title } : {}),
        ...(doc.uri !== undefined ? { uri: doc.uri } : {}),
    };
}
