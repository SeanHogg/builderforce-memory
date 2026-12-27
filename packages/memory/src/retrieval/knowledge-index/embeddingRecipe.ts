import type { EmbedderDeclaration } from './embedderChain.js';

/** A declaration without a history only accepts the revision it names. */
export function acceptedRevisions(link: EmbedderDeclaration): readonly string[] {
    return link.acceptedRevisions ?? [link.revision];
}

/** The recipe an engine reports in its support record and on every answer. */
export interface EmbedRecipe {
    pooling: string;
    normalised: boolean;
    revision: string;
}

/** Validate the host's declaration even when a caller supplies the revision seen earlier. */
export function checkRecipe(link: EmbedderDeclaration, got: EmbedRecipe, revision?: string): void {
    const accepted = acceptedRevisions(link);
    if (got.pooling === link.pooling && got.normalised === link.normalised && accepted.includes(got.revision)
        && (revision === undefined || got.revision === revision)) return;
    const why = revision === undefined
        ? "bump the declaration's revision with the engine's"
        : 'the engine changed its recipe, so these vectors cannot be compared with the ones before';
    throw new Error(
        `embedder ${link.id}: the engine's recipe (${got.pooling}, ${got.normalised ? 'l2' : 'raw'}, ${got.revision}) is not the declared one ` +
        `(${link.pooling}, ${link.normalised ? 'l2' : 'raw'}, ${revision ?? accepted.join(' or ')}); ${why}`,
    );
}

/**
 * An unavailable engine leaves the label unknown. Only engines predating both recipe fields
 * used the implicit r1 recipe. A model-specific entry is required whenever a key is declared.
 */
export function engineEmbeddingRevision(support: object | null | undefined, link: EmbedderDeclaration): string | undefined {
    if (!support) return undefined;
    const { embedding, embeddingModels } = support as { embedding?: unknown; embeddingModels?: Record<string, unknown> | null };
    const { engineKey } = link;
    if (engineKey === undefined && embedding === undefined && embeddingModels === undefined && acceptedRevisions(link).includes('r1')) return 'r1';
    if (engineKey !== undefined && !(embeddingModels && Object.hasOwn(embeddingModels, engineKey))) {
        throw new Error(`embedder ${link.id}: this engine does not state how it embeds ${engineKey}, so it is not used for it. Update the engine`);
    }
    const stated = engineKey === undefined ? embedding : embeddingModels![engineKey];
    const recipe = (typeof stated === 'object' && stated !== null ? stated : {}) as Partial<EmbedRecipe>;
    if (typeof recipe.revision !== 'string') throw new Error(`embedder ${link.id}: the engine's support record states no readable embedding recipe (${JSON.stringify(stated) ?? 'none'})`);
    checkRecipe(link, recipe as EmbedRecipe);
    return recipe.revision;
}
