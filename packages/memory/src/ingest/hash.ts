/**
 * ingest/hash.ts — the content hash every ingest consumer shares (the pipeline's chunk
 * hashes, the knowledge graph's extracted output and card hashes). A leaf module, so
 * `ingest/docsExtract.ts` can use it without an import cycle through the pipeline.
 * (SHA-256 digests live in `retrieval/knowledge-index/sha256.ts`.)
 */

/**
 * FNV-1a, 32-bit, rendered as hex.
 *
 * A content hash here answers "did this chunk change", not "was this chunk
 * tampered with", so a fast non-cryptographic hash is the right tool — and it is
 * synchronous, unlike WebCrypto, which keeps chunking a pure function.
 */
export function hashText(text: string): string {
    let hash = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) {
        hash ^= text.charCodeAt(i);
        hash = Math.imul(hash, 0x01000193) >>> 0;
    }
    return hash.toString(16).padStart(8, '0');
}

/**
 * Document-level content hash: two independent 32-bit FNV-1a lanes → 16 hex chars. Synchronous and
 * portable; used for change detection, not security. This is the webcontainers `contentHash` moved in
 * verbatim, because persisted knowledge documents (IndexedDB `bfwc-memory-knowledge`) carry exactly
 * these hashes: a different width would re-ingest every unchanged document once.
 */
export function hashText64(text: string): string {
    let a = 0x811c9dc5;
    let b = 0x01000193 ^ 0x5bd1e995;
    for (let i = 0; i < text.length; i++) {
        const c = text.charCodeAt(i);
        a = Math.imul(a ^ c, 0x01000193);
        b = Math.imul(b ^ c, 0x01000193) ^ (b >>> 13);
    }
    return (a >>> 0).toString(16).padStart(8, '0') + (b >>> 0).toString(16).padStart(8, '0');
}
