/**
 * chunkRecord.ts — code CHUNK records in the knowledge index.
 *
 * The index holds cards (a path or a symbol, no body). A chunk record is the same
 * `IndexDoc` shape carrying a definition-sized slice of a file's BODY, so the lexical
 * and dense tiers can find code by what it says, not only by what it is called. There
 * is no second storage format: a chunk record serializes, digests, compacts and
 * re-embeds like any other doc, and an index that holds no chunk records is
 * byte-for-byte what it was before this module existed.
 *
 * The cutting itself (which lines make a chunk) belongs to `@builderforce/code/chunk`;
 * this module only turns a cut into a doc and back, so every host names a chunk the
 * same way. Pure and zero-dependency.
 */

import type { IndexDoc } from './types.js';

/** What identifies a chunk: the file (by content hash, so an edit retires its chunks), the line span and the symbol. */
export interface ChunkRecordRef {
    path: string;
    /** The file's content hash. A changed file gets new ids, so stale chunks never match. */
    hash: string;
    /** 1-based, inclusive. */
    startLine: number;
    endLine: number;
    symbol?: string;
}

/** A chunk and its body. */
export interface ChunkRecord extends ChunkRecordRef {
    body: string;
}

/** The slice a chunk covers: the file's lines `startLine..endLine`, joined with `\n`. */
export function chunkRecordBody(lines: readonly string[], chunk: { startLine: number; endLine: number }): string {
    return lines.slice(chunk.startLine - 1, chunk.endLine).join('\n');
}

/** The doc id of a chunk. A JSON array, so no path or symbol can collide with another field. */
export function chunkRecordId(ref: ChunkRecordRef): string {
    return JSON.stringify([ref.path, ref.hash, ref.startLine, ref.endLine, ref.symbol ?? '']);
}

/** The inverse of {@link chunkRecordId}; `undefined` for any id that is not a chunk record's (a card id, say). */
export function parseChunkRecordId(id: string): ChunkRecordRef | undefined {
    if (!id.startsWith('[')) return undefined;
    let parsed: unknown;
    try {
        parsed = JSON.parse(id);
    } catch {
        return undefined;
    }
    if (!Array.isArray(parsed) || parsed.length !== 5) return undefined;
    const [path, hash, startLine, endLine, symbol] = parsed as unknown[];
    if (typeof path !== 'string' || typeof hash !== 'string' || typeof symbol !== 'string') return undefined;
    if (!Number.isSafeInteger(startLine) || !Number.isSafeInteger(endLine)) return undefined;
    return { path, hash, startLine: startLine as number, endLine: endLine as number, ...(symbol ? { symbol } : {}) };
}

/**
 * One chunk as an index doc. The text leads with the path and the symbol, so a query for
 * a file or a name matches the chunk lexically as well as the body does; the exact keys
 * are the path, its basename and the symbol.
 */
export function chunkRecordDoc(record: ChunkRecord): IndexDoc {
    const base = record.path.slice(record.path.lastIndexOf('/') + 1);
    return {
        id: chunkRecordId(record),
        text: `${record.path}\n${record.symbol ?? ''}\n${record.body}`,
        keys: [record.path, base, ...(record.symbol ? [record.symbol] : [])],
    };
}

/** Every chunk of one file as an index doc, bodies cut from the file's `lines`. */
export function chunkRecordDocs(
    file: { path: string; hash: string; lines: readonly string[] },
    chunks: ReadonlyArray<{ startLine: number; endLine: number; symbol?: string }>,
): IndexDoc[] {
    return chunks.map((chunk) => chunkRecordDoc({
        path: file.path,
        hash: file.hash,
        startLine: chunk.startLine,
        endLine: chunk.endLine,
        ...(chunk.symbol ? { symbol: chunk.symbol } : {}),
        body: chunkRecordBody(file.lines, chunk),
    }));
}
