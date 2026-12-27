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
 * {@link QWEN3_EMBEDDING} is declared but in no chain yet. Making it the default is one edit: put it FIRST in
 * {@link EMBEDDER_CHAIN} and keep Bonsai right after it. Hosts read the earlier default there: its index files are
 * what theirs starts from, and its engine revisions are what an app still on it writes.
 *
 * Bonsai's width is not declared: the engine reads it from the weights (the GGUF's
 * `embedding_length`) and the port reports what the engine returned.
 */

import { formatEmbeddingFingerprint, type EmbeddingPooling } from './fingerprint.js';
import { acceptedRevisions } from './embeddingRecipe.js';
import type { DenseRanking } from './types.js';

/** Where an embedder runs. */
export type EmbedderSurface = 'vscode' | 'agent-runtime' | 'browser' | 'api';

export interface EmbedderDeclaration {
    /** The chain link's id — what a host's warm source reports itself as. */
    id: string;
    /** The engine that runs it: `bfi` (our own, native or wasm) or a hosted API. */
    engine: 'bfi' | 'workers-ai' | 'hosted-api';
    vendor: string;
    model: string;
    /**
     * The engine's own name for the model in its per-model recipes (`support().embeddingModels`). With it, only that entry
     * says how the engine embeds this model. Absent ⇒ the engine's one general recipe (`support().embedding`).
     */
    engineKey?: string;
    /** The embed recipe's revision (text preparation + pooling). Bump it when either changes. */
    revision: string;
    /**
     * Every revision the link's engine may report, oldest first; absent ⇒ only `revision`. The order is a rule: a store
     * holding a later revision's vectors is never rebuilt for an engine that reports an earlier one. A host labels vectors
     * with the revision the ENGINE reported, never with `revision`.
     */
    acceptedRevisions?: readonly string[];
    pooling: EmbeddingPooling;
    normalised: boolean;
    /** The fixed width, where a vendor states one. Absent ⇒ read from the loaded model. */
    dimension?: number;
    /** How a search weighs this model's vectors against its text matches (`EmbedderPort.ranking`). Absent ⇒ the index's own. */
    ranking?: DenseRanking;
    /** The surfaces that run this link. */
    surfaces: readonly EmbedderSurface[];
}

const BONSAI_LEGACY = ['r1', 'r2'] as const;

/**
 * Bonsai 4B. Recipe `r1`: the input's tokens, then the model's end-of-sequence token; the
 * hidden state of that LAST token after the output norm is the vector (the Qwen3-Embedding
 * convention), L2-normalised. Recipe `r2` is `r1` with the model's own YaRN position scaling
 * applied, which `r1` engines left out, so the two give different vectors for one text.
 *
 * `revision` stays `r1`: installed readers compare an engine's answer with it and refuse any
 * other. The new engine requires a rebuild. Native r4 and browser r4-web are
 * separate successors of r2. Their vectors must never share an index.
 */
const BONSAI: EmbedderDeclaration = {
    id: 'bonsai',
    engine: 'bfi',
    vendor: 'bfi',
    model: 'bonsai-4b-q1_0',
    revision: 'r1',
    acceptedRevisions: [...BONSAI_LEGACY, 'r4'],
    pooling: 'last-token',
    normalised: true,
    surfaces: ['vscode', 'agent-runtime', 'browser'],
};

/**
 * Qwen3-Embedding 0.6B, the official Q8_0 GGUF. The engine's `r3` recipe: last-token pooling, L2-normalised, 1,024 wide.
 * The generic recipe cannot identify this model. Only its per-model entry is accepted. A question is
 * embedded as it is, with no instruction before it. Native hosts only: the browser engine's vectors are not the same.
 */
export const QWEN3_EMBEDDING: EmbedderDeclaration = {
    id: 'qwen3-embedding',
    engine: 'bfi',
    vendor: 'bfi',
    model: 'qwen3-embedding-0.6b-q8_0',
    engineKey: 'qwen3-embedding-0.6b',
    revision: 'r3',
    acceptedRevisions: ['r3'],
    pooling: 'last-token',
    normalised: true,
    dimension: 1024,
    ranking: { rrfK: 10, vectorWeight: 3 },
    surfaces: ['vscode', 'agent-runtime'],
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

/** The chain in order: the default first, then the defaults before it (newest first), then the cloud failover. */
export const EMBEDDER_CHAIN: readonly EmbedderDeclaration[] = [BONSAI, CLOUD_FAILOVER];

/** The hosted embedding APIs a user may configure on a host (opt-in; never in {@link EMBEDDER_CHAIN}'s default order). */
export type HostedEmbedderProvider = 'openai' | 'gemini' | 'voyage';

/**
 * What the chain knows about each hosted provider: its default model, the prefixes a user's
 * config may put on a model id (`openai/text-embedding-3-small`), and each model's input cap.
 * This is where those model ids live. A host's HTTP adapter names none.
 */
export const HOSTED_EMBEDDER_PROVIDERS: Readonly<Record<HostedEmbedderProvider, {
    defaultModel: string;
    prefixes: readonly string[];
    maxInputTokens: Readonly<Record<string, number>>;
}>> = {
    openai: {
        defaultModel: 'text-embedding-3-small',
        prefixes: ['openai/'],
        maxInputTokens: { 'text-embedding-3-small': 8192, 'text-embedding-3-large': 8192, 'text-embedding-ada-002': 8191 },
    },
    gemini: {
        defaultModel: 'gemini-embedding-001',
        prefixes: ['models/', 'gemini/', 'google/'],
        maxInputTokens: { 'text-embedding-004': 2048 },
    },
    voyage: {
        defaultModel: 'voyage-4-large',
        prefixes: ['voyage/'],
        maxInputTokens: { 'voyage-3': 32000, 'voyage-3-lite': 16000, 'voyage-code-3': 32000 },
    },
};

/** `model` as the provider names it: trimmed, its config prefixes dropped, the default when empty. */
export function hostedEmbedderModel(provider: HostedEmbedderProvider, model: string | undefined): string {
    const data = HOSTED_EMBEDDER_PROVIDERS[provider];
    let name = (model ?? '').trim();
    for (let stripped = true; stripped;) {
        stripped = false;
        for (const prefix of data.prefixes) {
            if (name.startsWith(prefix)) {
                name = name.slice(prefix.length);
                stripped = true;
            }
        }
    }
    return name || data.defaultModel;
}

/**
 * The chain link of a user-configured hosted provider: its own vendor and model, so its
 * fingerprint is never Bonsai's and a store written by one is re-embedded, not mixed, when
 * the user changes provider or model. The width is the API's answer, measured by the host.
 */
export function hostedEmbedderLink(provider: HostedEmbedderProvider, model?: string): EmbedderDeclaration {
    return {
        id: `hosted-${provider}`,
        engine: 'hosted-api',
        vendor: provider,
        model: hostedEmbedderModel(provider, model),
        revision: 'r1',
        pooling: 'vendor',
        normalised: false,
        surfaces: ['agent-runtime'],
    };
}

/** Parallel histories. A browser revision never ranks above or below its native counterpart. */
const HOST_RECIPES = [
    { native: BONSAI, web: { revision: BONSAI.revision, acceptedRevisions: [...BONSAI_LEGACY, 'r4-web'] } },
    { native: QWEN3_EMBEDDING, web: { revision: 'r3-web', acceptedRevisions: ['r3-web'] } },
] as const;

/** Select a declared model's recipe before checking support, naming stores or fingerprinting answers.
 * Surface eligibility is unchanged. Requesting a recipe alone never enables a model on a new surface.
 */
export function embedderForHost(link: EmbedderDeclaration, host: 'native' | 'web'): EmbedderDeclaration {
    const pair = HOST_RECIPES.find(({ native }) =>
        link.engine === native.engine && link.vendor === native.vendor && link.model === native.model && link.id === native.id);
    if (!pair || (host === 'native' && link === pair.native)) return link;
    const recipe = pair[host];
    return { ...link, revision: recipe.revision, acceptedRevisions: recipe.acceptedRevisions };
}

/** The links a surface runs, in chain order. */
export function embedderChainFor(surface: EmbedderSurface): readonly EmbedderDeclaration[] {
    return EMBEDDER_CHAIN.filter((link) => link.surfaces.includes(surface))
        .map((link) => embedderForHost(link, surface === 'browser' ? 'web' : 'native'));
}

/**
 * The fingerprint a link's vectors carry at `dimension` (the engine's measured width, or
 * the declaration's own). Throws when neither names one.
 *
 * `revision` is the one the ENGINE reported, and it must be one the link accepts. Pass it for
 * every link that runs on our own engine (`bfi`): without it the label is the declared
 * `link.revision`, which says nothing about the vectors a newer engine made. Leave it out only
 * for a link whose vendor reports no revision (a hosted API, Workers AI).
 */
export function declaredEmbedderFingerprint(
    link: EmbedderDeclaration, dimension: number | undefined = link.dimension, revision: string = link.revision,
): string {
    const accepted = acceptedRevisions(link);
    if (!accepted.includes(revision)) throw new Error(`embedder ${link.id}: revision ${revision} is not accepted (${accepted.join(', ')})`);
    if (dimension === undefined) throw new Error(`embedder ${link.id}: no dimension declared or measured`);
    if (link.dimension !== undefined && dimension !== link.dimension) {
        throw new Error(`embedder ${link.id}: measured ${dimension} dimensions, declared ${link.dimension}`);
    }
    return formatEmbeddingFingerprint({
        vendor: link.vendor,
        model: link.model,
        revision,
        dimension,
        pooling: link.pooling,
        normalised: link.normalised,
    });
}
