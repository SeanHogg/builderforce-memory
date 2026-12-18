/**
 * The canonical memory tool contract (`@seanhogg/builderforce-memory/tool-contract`) as zod raw shapes —
 * the only place this package turns a contract parameter into a zod type, so a schema is never written twice.
 *
 * A shape holds ONLY the parameters this server honours: a pre-v2 name (`topK`, `k`, `ttl_days`, …) or an
 * unsupported canonical parameter (`scope`) is never advertised. The transports wrap every shape in a LOOSE
 * object (`toolInputSchema`, tool-core.ts), so such a key still reaches the handler instead of being stripped,
 * and the handler's `memoryArgsError` answers with the contract text
 * (`<tool> failed: topK was renamed to limit in memory tool contract v2.`) on every transport.
 */

import { z } from "zod";
import {
    MEMORY_PARAMS,
    MEMORY_TOOL_PARAMS,
    memoryParamDescription,
    type MemoryParamName,
    type MemoryToolName,
    type UnsupportedMemoryParams,
} from "@seanhogg/builderforce-memory/tool-contract";

export interface MemoryZodOptions {
    /** `limit`'s cap for this deployment (the server's `maxResults`). */
    readonly limitMax?: number;
    /** Canonical parameters this server cannot honour → why. Left out of the shape; the handler rejects them. */
    readonly unsupported?: UnsupportedMemoryParams;
    /** Per-parameter description additions. */
    readonly notes?: Readonly<Partial<Record<MemoryParamName, string>>>;
}

function zodFor(name: MemoryParamName, max: number | undefined, description: string): z.ZodTypeAny {
    const spec = MEMORY_PARAMS[name];
    if (spec.type === "string[]") return z.array(z.string()).describe(description);
    if (spec.values) return z.enum(spec.values as [string, ...string[]]).describe(description);
    if (spec.type === "string") return z.string().describe(description);
    let n = spec.type === "integer" ? z.number().int() : z.number();
    if (spec.min !== undefined) n = n.min(spec.min);
    const cap = max ?? spec.max;
    if (cap !== undefined) n = n.max(cap);
    return n.describe(description);
}

/** `limit`'s note: the deployment cap, then the caller's own note — neither replaces the other. */
function noteFor(name: MemoryParamName, options: MemoryZodOptions): string | undefined {
    const note = options.notes?.[name];
    if (name !== "limit" || !options.limitMax) return note;
    const cap = `(max ${options.limitMax})`;
    return note ? `${cap} ${note}` : cap;
}

/** The zod raw shape of `tool`: the canonical parameters this server honours, nothing else. */
export function memoryZodShape(tool: MemoryToolName, options: MemoryZodOptions = {}): z.ZodRawShape {
    const unsupported = options.unsupported ?? {};
    const { required, optional } = MEMORY_TOOL_PARAMS[tool];
    const shape: Record<string, z.ZodTypeAny> = {};
    for (const name of [...required, ...optional]) {
        if (unsupported[name]) continue;
        const max = name === "limit" ? options.limitMax : undefined;
        const field = zodFor(name, max, memoryParamDescription(name, noteFor(name, options)));
        shape[name] = required.includes(name) ? field : field.optional();
    }
    return shape;
}
