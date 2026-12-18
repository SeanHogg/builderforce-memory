/**
 * The framework-neutral tool shape every tool family here is written in (memory,
 * gateway cost, experience), and the result helpers they share. Each transport maps
 * a {@link MemoryTool} 1:1 onto Agent-SDK `tool()` or MCP `registerTool()`.
 */

import type { CallToolResult } from "@seanhogg/builderforce-mcp/protocol";
import { z } from "zod";
import { memoryFailureText } from "@seanhogg/builderforce-memory/tool-contract";

/** The MCP CallToolResult shape both server frameworks expect. */
export interface ToolResult extends CallToolResult {
    content: Array<{ type: "text"; text: string }>;
}

/** A framework-neutral tool: maps 1:1 onto Agent-SDK `tool()` and MCP `registerTool()`. */
export interface MemoryTool {
    name: string;
    /** Model-facing name for the shared catalog when it differs from the stable tool ID. */
    advertisedName?: string;
    description: string;
    effect?: "read" | "write";
    /** Zod *raw shape* (e.g. `{ query: z.string() }`), not a ZodObject. */
    inputSchema: z.ZodRawShape;
    handler: (args: Record<string, unknown>) => Promise<ToolResult>;
}

/**
 * The input schema EVERY transport registers for `tool` (catalog, MCP `registerTool`, Agent-SDK `tool`):
 * its raw shape as a LOOSE object. A strict or stripping object would drop a key the tool does not
 * advertise before the handler runs, so a renamed (`topK`) or unsupported (`scope`) parameter would be
 * ignored silently; loose, it reaches the handler, which rejects it with the memory contract's text.
 */
export function toolInputSchema(tool: Pick<MemoryTool, "inputSchema">) {
    return z.looseObject(tool.inputSchema);
}

export function clip(s: string, n: number): string {
    return s.length <= n ? s : `${s.slice(0, n)}…`;
}

export function ok(text: string): ToolResult {
    return { content: [{ type: "text", text }] };
}

export function fail(text: string): ToolResult {
    return { content: [{ type: "text", text }], isError: true };
}

/** The one error text for a tool whose handler threw: `<tool> failed: <error>`. */
export function failTool(name: string, err: unknown): ToolResult {
    return fail(memoryFailureText(name, err));
}

/** A structured result, as indented JSON — for tools a program reads as well as a model. */
export function okJson(value: unknown): ToolResult {
    return ok(JSON.stringify(value, null, 2));
}
