/**
 * knowledge-memory/text.ts — capture normalisation and chunking for the knowledge layer.
 * Chunk SPLITTING is the package's `chunkText`; this adds the browser citation offsets.
 */

import { chunkText as splitText, type ChunkOptions } from '../retrieval/chunk.js';

export type { ChunkOptions } from '../retrieval/chunk.js';

export interface TextChunk {
    text: string;
    index: number;
    start: number;
}

/** Capture normalisation: unify newlines, collapse runs of spaces/blank lines, trim. */
export function normalizeText(text: string): string {
    return text
        .replace(/\r\n?/g, '\n')
        .replace(/[ \t]+/g, ' ')
        .replace(/ *\n */g, '\n')
        .replace(/\n{3,}/g, '\n\n')
        .trim();
}

/** Chunks `text`, retaining citation offsets for hard-split chunks. */
export function chunkText(text: string, opts: ChunkOptions = {}): TextChunk[] {
    const trimmed = text.trim();
    return splitText(trimmed, opts).map((chunk) => ({
        ...chunk,
        start: chunk.start || Math.max(0, trimmed.indexOf(chunk.text)),
    }));
}
