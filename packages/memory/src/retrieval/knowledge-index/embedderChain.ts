/**
 * embedderChain.ts — the declared embedder chain, as DATA.
 *
 * ONE default embedding model for every host that can run it: Bonsai 4B (PrismML's 1-bit
 * Qwen3-based model, GGUF `Q1_0`) on the `bfi` engine — natively through `bfi-node` in the
 * editor and the agent runtime, in the browser through `bfi-web`. A host that cannot load it
 * (the Cloudflare Worker API) names its failover here too, and the failover's fingerprint
 * differs from Bonsai's, so the two vectors are never mixed.
 *
 * This is the only place the embedding models are named. A host picks its links with
 * `embedderChainFor(surface)` and builds its `EmbedderPort` fingerprint with
 * `declaredEmbedderFingerprint` — there is no per-host model default and no branch on a
 * model id. The model id `bonsai-4b-q1_0` is the local-inference catalog's row for the
 * model; a test in agent-tools holds the two together.
 *
 * Bonsai's width is not declared: the engine reads it from the weights (the GGUF's
 * `embedding_length`) and the port reports what the engine returned.
 */

import { formatEmbeddingFingerprint, type EmbeddingPooling } from './fingerprint.js';

/** Where an embedder runs. */
export type EmbedderSurface = 'vscode' | 'agent-runtime' | 'browser' | 'api';

export interface EmbedderDeclaration {
    /** The chain link's id — what a host's warm source reports itself as. */
    id: string;
    /** The engine that runs it: `bfi` (our own, native or wasm) or a hosted API. */
    engine: 'bfi' | 'workers-ai';
    vendor: string;
    model: string;
    /** The embed recipe's revision (text preparation + pooling). Bump it when either changes. */
    revision: string;
    pooling: EmbeddingPooling;
    normalised: boolean;
    /** The fixed width, where a vendor states one. Absent ⇒ read from the loaded model. */
    dimension?: number;
    /** The surfaces that run this link. */
    surfaces: readonly EmbedderSurface[];
}

/**
 * Bonsai 4B. Recipe `r1`: the input's tokens, then the model's end-of-sequence token; the
 * hidden state of that LAST token after the output norm is the vector (the Qwen3-Embedding
 * convention), L2-normalised.
 */
const BONSAI: EmbedderDeclaration = {
    id: 'bonsai',
    engine: 'bfi',
    vendor: 'bfi',
    model: 'bonsai-4b-q1_0',
    revision: 'r1',
    pooling: 'last-token',
    normalised: true,
    surfaces: ['vscode', 'agent-runtime', 'browser'],
};

/** The cloud failover for hosts that cannot load Bonsai: Workers AI bge-m3 (the account's free quota). */
const CLOUD_FAILOVER: EmbedderDeclaration = {
    id: 'cloud-failover',
    engine: 'workers-ai',
    vendor: 'cloudflare',
    model: '@cf/baai/bge-m3',
    revision: 'r1',
    pooling: 'vendor',
    normalised: false,
    dimension: 1024,
    surfaces: ['api'],
};

/** The chain in order: the default first. */
export const EMBEDDER_CHAIN: readonly EmbedderDeclaration[] = [BONSAI, CLOUD_FAILOVER];

/** The links a surface runs, in chain order. */
export function embedderChainFor(surface: EmbedderSurface): readonly EmbedderDeclaration[] {
    return EMBEDDER_CHAIN.filter((link) => link.surfaces.includes(surface));
}

/**
 * The fingerprint a link's vectors carry at `dimension` (the engine's measured width, or
 * the declaration's own). Throws when neither names one.
 */
export function declaredEmbedderFingerprint(link: EmbedderDeclaration, dimension: number | undefined = link.dimension): string {
    if (dimension === undefined) throw new Error(`embedder ${link.id}: no dimension declared or measured`);
    if (link.dimension !== undefined && dimension !== link.dimension) {
        throw new Error(`embedder ${link.id}: measured ${dimension} dimensions, declared ${link.dimension}`);
    }
    return formatEmbeddingFingerprint({
        vendor: link.vendor,
        model: link.model,
        revision: link.revision,
        dimension,
        pooling: link.pooling,
        normalised: link.normalised,
    });
}
