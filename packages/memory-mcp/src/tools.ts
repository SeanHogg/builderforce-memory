/**
 * Framework-agnostic MCP tool definitions over a MemoryBackend.
 *
 * Defined once here, then registered into whichever server framework a
 * transport uses — the Claude Agent SDK's `tool()` (in-process) or the MCP
 * SDK's `registerTool()` (stdio/HTTP). Both accept the same (name, description,
 * zod raw shape, handler→CallToolResult) shape, so the handlers below are the
 * single source of truth.
 *
 * Token-saving is enforced HERE, server-side, regardless of what the model
 * asks for: recall is top-K (capped), each entry's content is truncated, and
 * there is deliberately no "return everything" tool. Moving memory out of the
 * prompt only saves tokens if recall is selective — a tool that dumps the whole
 * store back into context is more expensive than inlining it.
 */

import { z } from "zod";
import type { MemoryBackend, RankedRecall, RecallHit, RecallMethod } from "./backend.js";
import { CONTENT_LOST_LABEL, type RecallProbe } from "./compaction.js";
import { appendCompactionTools } from "./compaction-tools.js";
import { buildExperienceTools } from "./experience/tools.js";
import type { ExperienceHost } from "./experience/host.js";
import { appendGatewayCostTools } from "./gateway-tools.js";
import { appendHistoryTool } from "./history-tools.js";
import { failTool, ok, type MemoryTool, type ToolResult } from "./tool-core.js";
import {
    formatMemoryHit,
    memoryArgsError,
    memoryForgotText,
    memoryRememberedText,
    type UnsupportedMemoryParams,
} from "@seanhogg/builderforce-memory/tool-contract";
import { memoryZodShape } from "./tool-contract-zod.js";

export type { MemoryTool, ToolResult } from "./tool-core.js";

export interface MemoryToolsOptions {
    /** Hard cap on entries any recall tool returns to the model. Default 5. */
    maxResults?: number;
    /** Max characters of each entry's content surfaced to the model. Default 500. */
    maxContentChars?: number;
    /** Expose write tools (remember/forget). Default true; forced false if the backend is read-only. */
    writable?: boolean;
    /**
     * BuilderForce gateway base URL (e.g. https://api.builderforce.ai). When set
     * together with {@link gatewayApiKey}, the cost/efficiency tools are exposed.
     */
    gatewayUrl?: string;
    /** A `bfk_*` tenant API key. Required (with {@link gatewayUrl}) for cost tools. */
    gatewayApiKey?: string;
    /**
     * Experience (demonstrations, Train Once skills, runs, training the private model).
     * When present and the server is writable, the experience tools are registered
     * beside the memory tools. See {@link createExperienceHost}.
     */
    experience?: ExperienceHost | null;
    /**
     * The local model `memory_compact` proves absorption with before it stubs a
     * fact (see `planLosslessCompaction`). Null/absent → compaction stubs nothing
     * and says why. The bins pass `lazyRecallProbe()` (the configured Evermind).
     */
    recallProbe?: RecallProbe | null;
    /**
     * Reads a restore source by path for `memory_restore`. Only hosts that may read
     * their own disk pass it (the stdio bin); without it the tool takes inline JSON
     * only, so a networked server never reads a caller-named file.
     */
    readRestoreFile?: (path: string) => Promise<string>;
}

const DEFAULT_MAX_RESULTS = 5;
const DEFAULT_MAX_CONTENT = 500;

/**
 * How the ordering was produced, in one line the model can read.
 *
 * A semantic ranking that silently degraded to word overlap is indistinguishable
 * from one that did not - which is exactly how "recall got worse" stays invisible.
 * Naming the ranker (the same `embedding` / `lexical` vocabulary the gateway's
 * Evermind recall result reports) makes the degrade legible instead.
 */
const RANKER_LINE: Record<RecallMethod, string> = {
    embedding: "Ranked by: semantic recall (SSM embedding fused with lexical).",
    lexical: "Ranked by: lexical recall (fallback - no embedding model loaded).",
};

/** A stub whose original is gone is surfaced WITH the label, never as a plain fact. */
const hitLabel = (h: RecallHit): string | undefined => (h.contentLost ? CONTENT_LOST_LABEL : undefined);

function renderHits(hits: RecallHit[], maxChars: number, method?: RecallMethod): string {
    const ranker = method ? `\n${RANKER_LINE[method]}` : "";
    if (hits.length === 0) return `No matching memories.${ranker}`;
    return hits.map((h) => formatMemoryHit({ ...h, label: hitLabel(h) }, maxChars)).join("\n") + ranker;
}

/**
 * What this server cannot honour of the canonical contract (`tool-contract.ts`): rejected, never
 * dropped. The backend keeps one flat store with no visibility levels, so `scope` has nothing to bind to.
 */
const UNSUPPORTED_REMEMBER: UnsupportedMemoryParams = {
    scope: "this memory server keeps one flat store; omit scope.",
};

/**
 * Recall through the backend's BEST available path: `recallRanked` when the backend
 * can name its ranker, plain `recall` otherwise. One helper, so every recall-shaped
 * tool reports the method identically - or stays silent identically.
 */
async function rankedRecall(
    backend: MemoryBackend,
    query: string,
    topK: number,
): Promise<Partial<RankedRecall> & { hits: RecallHit[] }> {
    if (backend.recallRanked) return backend.recallRanked(query, topK);
    return { hits: await backend.recall(query, topK) };
}

/**
 * Builds the memory tool set bound to `backend`. Write tools are included only
 * when `writable` is not false AND the backend actually implements them.
 */
export function buildMemoryTools(backend: MemoryBackend, opts: MemoryToolsOptions = {}): MemoryTool[] {
    const maxResults = Math.max(1, opts.maxResults ?? DEFAULT_MAX_RESULTS);
    const maxContent = Math.max(80, opts.maxContentChars ?? DEFAULT_MAX_CONTENT);
    const writable = opts.writable !== false;

    const tools: MemoryTool[] = [
        {
            name: "memory_recall",
            effect: "read",
            description:
                "Semantically recall the most relevant stored memories for a query. " +
                "Call this BEFORE answering whenever the task may depend on prior context, user " +
                "preferences, project decisions, or facts learned in earlier sessions — instead of " +
                "assuming that context is already in your prompt. Returns a small ranked set, not the " +
                "whole store.",
            inputSchema: memoryZodShape("memory_recall", { limitMax: maxResults }),
            handler: async (args) => {
                try {
                    const rejected = memoryArgsError("memory_recall", args);
                    if (rejected) return failTool("memory_recall", rejected);
                    const query = String(args["query"] ?? "");
                    if (!query.trim()) return failTool("memory_recall", "query is required.");
                    const limit = Math.min(maxResults, Number(args["limit"] ?? maxResults));
                    const ranked = await rankedRecall(backend, query, limit);
                    return ok(renderHits(ranked.hits.slice(0, maxResults), maxContent, ranked.method));
                } catch (err) {
                    return failTool("memory_recall", err);
                }
            },
        },
        {
            name: "memory_get",
            effect: "read",
            description:
                "Fetch a single memory by its exact key. Use when you already know the key " +
                "(e.g. one surfaced by memory_recall) and want its full, untruncated value.",
            inputSchema: {
                key: z.string().describe("The exact memory key."),
            },
            handler: async (args) => {
                try {
                    const key = String(args["key"] ?? "");
                    if (!key) return failTool("memory_get", "key is required.");
                    const hit = await backend.get(key);
                    // The contract's one hit line, unclipped (this tool returns the full value), key + label only.
                    return hit
                        ? ok(formatMemoryHit({ key: hit.key, content: hit.content, label: hitLabel(hit) }, Number.POSITIVE_INFINITY))
                        : ok(`No memory found for key "${key}".`);
                } catch (err) {
                    return failTool("memory_get", err);
                }
            },
        },
        {
            name: "memory_recall_by_tag",
            effect: "read",
            description:
                "List memories carrying a given tag (e.g. 'user', 'project', 'decision'). " +
                "Use to pull a known category of context rather than searching semantically.",
            inputSchema: {
                tag: z.string().describe("The tag to filter by."),
                limit: z
                    .number()
                    .int()
                    .min(1)
                    .max(maxResults)
                    .optional()
                    .describe(`Max entries to return (max ${maxResults}).`),
            },
            handler: async (args) => {
                try {
                    const tag = String(args["tag"] ?? "");
                    if (!tag) return failTool("memory_recall_by_tag", "tag is required.");
                    const limit = Math.min(maxResults, Number(args["limit"] ?? maxResults));
                    const hits = await backend.recallByTag(tag, limit);
                    return ok(renderHits(hits, maxContent));
                } catch (err) {
                    return failTool("memory_recall_by_tag", err);
                }
            },
        },
    ];

    // memory_history — only where the backend keeps past versions (history-tools.ts).
    appendHistoryTool(tools, backend, { maxResults, maxContent });

    if (writable && backend.remember) {
        tools.push({
            name: "memory_remember",
            effect: "write",
            description:
                "Persist a fact for future sessions. Call when you learn something durable and reusable: " +
                "a user preference, a project constraint, a decision and its rationale. Keep keys stable " +
                "and descriptive (e.g. 'user.preferred-language') so the same fact overwrites rather than " +
                "duplicating.",
            inputSchema: memoryZodShape("memory_remember", {
                unsupported: UNSUPPORTED_REMEMBER,
                notes: { key: "Reusing a key overwrites it." },
            }),
            handler: async (args) => {
                try {
                    const rejected = memoryArgsError("memory_remember", args, UNSUPPORTED_REMEMBER);
                    if (rejected) return failTool("memory_remember", rejected);
                    const key = String(args["key"] ?? "");
                    const content = String(args["content"] ?? "");
                    if (!key || !content) return failTool("memory_remember", "key and content are required.");
                    await backend.remember!({
                        key,
                        content,
                        tags: args["tags"] as string[] | undefined,
                        importance: args["importance"] as number | undefined,
                        ttlMs: args["ttlMs"] as number | undefined,
                    });
                    return ok(memoryRememberedText(key));
                } catch (err) {
                    return failTool("memory_remember", err);
                }
            },
        });
    }

    // memory_compact + memory_restore — the lossless compaction pair (compaction-tools.ts).
    if (writable && backend.remember) appendCompactionTools(tools, backend, opts);

    if (writable && backend.forget) {
        tools.push({
            name: "memory_forget",
            effect: "write",
            description: "Delete a memory by key. Use to remove a fact that is now wrong or obsolete.",
            inputSchema: memoryZodShape("memory_forget", { notes: { key: "The exact memory key to delete." } }),
            handler: async (args) => {
                try {
                    const rejected = memoryArgsError("memory_forget", args);
                    if (rejected) return failTool("memory_forget", rejected);
                    const key = String(args["key"] ?? "");
                    if (!key) return failTool("memory_forget", "key is required.");
                    await backend.forget!(key);
                    return ok(memoryForgotText(key));
                } catch (err) {
                    return failTool("memory_forget", err);
                }
            },
        });
    }

    if (writable && opts.experience) tools.push(...buildExperienceTools(opts.experience));

    // Gateway-backed cost tools — only when BOTH a gateway URL and key are
    // present, so memory-only deployments are unchanged.
    if (opts.gatewayUrl && opts.gatewayApiKey) {
        appendGatewayCostTools(tools, opts.gatewayUrl.replace(/\/+$/, ""), opts.gatewayApiKey);
    }

    return tools;
}
