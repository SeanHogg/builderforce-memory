/**
 * embedder.ts — the ONE single-text embedder seam, engine-free.
 *
 * Text in, vector out. The memory-engine's `EvermindTextEmbedder` satisfies it
 * structurally, so a host passes one straight in with no import dependency on the engine.
 * (The knowledge index's batch `EmbedderPort` is a different, batched seam.)
 */
export interface TextEmbedder {
    /** Embed `text` as a vector of length {@link dimensions} (normalised by the consumer, defensively). */
    embed(text: string): Promise<Float32Array>;
    readonly dimensions: number;
    /** Model+tokenizer identity. Vectors are only comparable within one fingerprint. */
    readonly fingerprint: string;
}
