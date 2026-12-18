/**
 * THE memory tool contract (MEM-G117, contract v2) — the one definition of the three tools every
 * memory implementation exposes: `memory_recall`, `memory_remember`, `memory_forget`.
 *
 * Zero-dependency and framework-neutral (it never touches the engine), so it is the single source for
 *   - the MCP server's zod schemas (`@seanhogg/builderforce-memory-mcp`, `tool-contract-zod.ts`),
 *   - the Builderforce agent-tools registry (JSON schema, via {@link memoryJsonSchema}),
 *   - the memory-lancedb plugin (JSON schema → TypeBox),
 *   - the docs (SKILL.md / READMEs say what this file says).
 * It is the `@seanhogg/builderforce-memory/tool-contract` subpath — a package every one of them already has.
 *
 * Canonical parameters, camelCase: `query`, `limit`, `key`, `content`, `tags`, `importance`, `ttlMs`,
 * `scope`. An implementation exposes only the parameters its backend can honour; it REJECTS the rest
 * (and the pre-v2 names, see {@link RENAMED_MEMORY_PARAMS}) with an error that says what to use,
 * instead of silently dropping them. Neither is ever advertised in a schema: the input schema stays open
 * to unknown keys so the handler's {@link memoryArgsError} sees them and answers with the contract text.
 *
 * Failure shape: MCP `isError: true` with ONE text block `<tool> failed: <message>`
 * ({@link memoryFailureText}). Success text for write tools: {@link memoryRememberedText} /
 * {@link memoryForgotText}; a recalled memory renders through {@link formatMemoryHit}.
 */

/** Bump when a parameter is renamed or removed again. Named in every rejection message. */
export const MEMORY_CONTRACT_VERSION = 2;

export const MEMORY_TOOL_NAMES = ['memory_recall', 'memory_remember', 'memory_forget'] as const;
export type MemoryToolName = (typeof MEMORY_TOOL_NAMES)[number];

export const MEMORY_SCOPES = ['tenant', 'project', 'ticket', 'agent'] as const;
export type MemoryScope = (typeof MEMORY_SCOPES)[number];

/** `ttlMs` is milliseconds. The pre-v2 `ttl_days` times this is the `ttlMs` that means the same. */
export const MEMORY_TTL_MS_PER_DAY = 86_400_000;

/** The longest `ttlMs` the contract accepts, in days (the Builderforce cloud store's own cap). */
export const MEMORY_TTL_MAX_DAYS = 365;

export type MemoryParamName = 'query' | 'limit' | 'key' | 'content' | 'tags' | 'importance' | 'ttlMs' | 'scope';

export interface MemoryParamSpec {
    readonly type: 'string' | 'integer' | 'number' | 'string[]';
    readonly description: string;
    readonly min?: number;
    readonly max?: number;
    readonly values?: readonly string[];
}

export const MEMORY_PARAMS: Readonly<Record<MemoryParamName, MemoryParamSpec>> = {
    query: { type: 'string', description: 'What to look for — a question, topic, or keywords.' },
    limit: { type: 'integer', min: 1, description: 'How many memories to return.' },
    key: { type: 'string', description: 'Stable, descriptive identifier of the memory.' },
    content: { type: 'string', description: 'The fact to store, as one concise line.' },
    tags: { type: 'string[]', description: 'Optional grouping tags.' },
    importance: { type: 'number', min: 0, max: 1, description: 'Importance 0–1 (default 0.5); higher surfaces earlier.' },
    ttlMs: {
        type: 'integer',
        min: 1,
        max: MEMORY_TTL_MAX_DAYS * MEMORY_TTL_MS_PER_DAY,
        description: `Optional time-to-live in MILLISECONDS (one day = ${MEMORY_TTL_MS_PER_DAY}; at most ${MEMORY_TTL_MAX_DAYS} days). Omit for facts that stay true indefinitely.`,
    },
    scope: {
        type: 'string',
        values: MEMORY_SCOPES,
        description:
            "How widely the fact is visible: 'agent' = only your own future runs; 'ticket' = this ticket's runs; 'project' (default) = every run on this project; 'tenant' = the whole workspace. Prefer the NARROWEST scope that is still true.",
    },
};

/** Which parameters each tool takes in the canonical contract (an implementation may expose a subset). */
export const MEMORY_TOOL_PARAMS: Readonly<Record<MemoryToolName, { readonly required: readonly MemoryParamName[]; readonly optional: readonly MemoryParamName[] }>> = {
    memory_recall: { required: ['query'], optional: ['limit'] },
    memory_remember: { required: ['key', 'content'], optional: ['tags', 'importance', 'ttlMs', 'scope'] },
    memory_forget: { required: ['key'], optional: [] },
};

/** A pre-v2 parameter name and what replaced it. */
export interface RenamedMemoryParam {
    readonly to: MemoryParamName;
    readonly tools: readonly MemoryToolName[];
    readonly note?: string;
}

/**
 * Every pre-v2 name any implementation took, scoped to the tool it belonged to (`tools`): the name is
 * rejected only on that tool. `text` / `memoryId` are memory-lancedb's (`memory_store` / `memory_forget`).
 */
export const RENAMED_MEMORY_PARAMS: Readonly<Record<string, RenamedMemoryParam>> = {
    topK: { to: 'limit', tools: ['memory_recall'] },
    k: { to: 'limit', tools: ['memory_recall'] },
    ttl_days: { to: 'ttlMs', tools: ['memory_remember'], note: `it is now in milliseconds: multiply days by ${MEMORY_TTL_MS_PER_DAY}` },
    text: { to: 'content', tools: ['memory_remember'] },
    memoryId: { to: 'key', tools: ['memory_forget'] },
};

const has = (args: Record<string, unknown>, name: string): boolean => Object.prototype.hasOwnProperty.call(args, name) && args[name] !== undefined;

/** The message for one renamed name, shared by every implementation (none advertises the old name). */
export function renamedMemoryParamMessage(name: string): string | null {
    const renamed = RENAMED_MEMORY_PARAMS[name];
    if (!renamed) return null;
    return `${name} was renamed to ${renamed.to} in memory tool contract v${MEMORY_CONTRACT_VERSION}${renamed.note ? ` (${renamed.note})` : ''}.`;
}

/** The first pre-v2 parameter present in `args` for `tool`, as an error message — or null. */
export function renamedMemoryParamError(tool: MemoryToolName, args: Record<string, unknown>): string | null {
    for (const [name, renamed] of Object.entries(RENAMED_MEMORY_PARAMS)) {
        if (renamed.tools.includes(tool) && has(args, name)) return renamedMemoryParamMessage(name);
    }
    return null;
}

/** `unsupported` maps a canonical parameter this implementation cannot honour to why. */
export type UnsupportedMemoryParams = Readonly<Partial<Record<string, string>>>;

export function unsupportedMemoryParamMessage(name: string, reason: string): string {
    return `${name} is not supported here: ${reason}`;
}

/** The first parameter in `args` this implementation declared unsupported, as an error — or null. */
export function unsupportedMemoryParamError(args: Record<string, unknown>, unsupported: UnsupportedMemoryParams): string | null {
    for (const [name, reason] of Object.entries(unsupported)) {
        if (reason && has(args, name)) return unsupportedMemoryParamMessage(name, reason);
    }
    return null;
}

/** Renamed first, then unsupported — the one pre-flight every handler runs before touching its backend. */
export function memoryArgsError(tool: MemoryToolName, args: Record<string, unknown>, unsupported: UnsupportedMemoryParams = {}): string | null {
    return renamedMemoryParamError(tool, args) ?? unsupportedMemoryParamError(args, unsupported);
}

/**
 * `<tool> failed: <message>` — the one failure text. The failure is reported with `isError: true`.
 * An `Error` contributes its message only (never `Error: …`), so every implementation reads the same.
 */
export function memoryFailureText(tool: string, err: unknown): string {
    return `${tool} failed: ${err instanceof Error ? err.message : String(err)}`;
}

export const memoryRememberedText = (key: string): string => `Remembered "${key}".`;
export const memoryForgotText = (key: string): string => `Forgot "${key}".`;

export interface MemoryHitLine {
    readonly key: string;
    readonly content: string;
    readonly score?: number;
    readonly tags?: readonly string[];
    /** Appended after the header (e.g. the content-lost label). */
    readonly label?: string;
}

/** One recalled memory as the model reads it: `• key score=… tags=[…]` then its (clipped) content. */
export function formatMemoryHit(hit: MemoryHitLine, maxChars: number): string {
    const tags = hit.tags?.length ? ` tags=[${hit.tags.join(', ')}]` : '';
    const score = hit.score != null ? ` score=${hit.score.toFixed(3)}` : '';
    const label = hit.label ? ` ${hit.label}` : '';
    const content = hit.content.length <= maxChars ? hit.content : `${hit.content.slice(0, maxChars)}…`;
    return `• ${hit.key}${score}${tags}${label}\n  ${content}`;
}

export interface MemoryJsonSchemaOptions {
    /** Canonical parameters this implementation does not expose. */
    readonly omit?: readonly MemoryParamName[];
    /** Per-parameter description additions (a cap, a backend note), appended to the canonical text. */
    readonly notes?: Readonly<Partial<Record<MemoryParamName, string>>>;
    /** Overrides for `max` (e.g. `limit`'s deployment cap). */
    readonly max?: Readonly<Partial<Record<MemoryParamName, number>>>;
}

/** The canonical description of `name`, with an implementation's note appended. */
export function memoryParamDescription(name: MemoryParamName, note?: string): string {
    return note ? `${MEMORY_PARAMS[name].description} ${note}` : MEMORY_PARAMS[name].description;
}

/** The tool's `inputSchema` as plain JSON Schema, built from the canonical parameter table. */
export function memoryJsonSchema(
    tool: MemoryToolName,
    options: MemoryJsonSchemaOptions = {},
): { type: 'object'; properties: Record<string, Record<string, unknown>>; required: string[] } {
    const omit = new Set<string>(options.omit ?? []);
    const properties: Record<string, Record<string, unknown>> = {};
    const { required, optional } = MEMORY_TOOL_PARAMS[tool];
    for (const name of [...required, ...optional]) {
        if (omit.has(name)) continue;
        const spec = MEMORY_PARAMS[name];
        const max = options.max?.[name] ?? spec.max;
        const description = memoryParamDescription(name, options.notes?.[name]);
        if (spec.type === 'string[]') properties[name] = { type: 'array', items: { type: 'string' }, description };
        else if (spec.values) properties[name] = { type: 'string', enum: [...spec.values], description };
        else {
            properties[name] = {
                type: spec.type,
                ...(spec.min !== undefined ? { minimum: spec.min } : {}),
                ...(max !== undefined ? { maximum: max } : {}),
                description,
            };
        }
    }
    return { type: 'object', properties, required: required.filter((name) => !omit.has(name)) };
}
