/**
 * `memory_history` — what a memory said before, split out of tools.ts the same way
 * the compaction pair is. Read-only: it reads one key through the server's own
 * backend, and takes no path, tenant or scope.
 */

import { z } from "zod";
import type { MemoryBackend, MemoryVersion } from "./backend.js";
import { isStub } from "./compaction.js";
import { clip, failTool, ok, type MemoryTool } from "./tool-core.js";

const TOOL_NAME = "memory_history";
/** A past version that was a compaction stub when it was replaced. */
const COMPACTED_LABEL = "(compacted: only this summary was kept)";
/** A date, or a date and time with its zone, so the instant never depends on the server's zone. */
const ISO_TIME = /^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2}))?$/;

function renderVersion(v: MemoryVersion, maxChars: number): string {
    const from = new Date(v.validFrom).toISOString();
    const to = v.validTo === undefined ? "now" : new Date(v.validTo).toISOString();
    const label = isStub(v.content) ? ` ${COMPACTED_LABEL}` : "";
    return `• ${from} → ${to}: ${clip(v.content, maxChars)}${label}`;
}

const validAt = (at: number) => (v: MemoryVersion): boolean =>
    v.validFrom <= at && at < (v.validTo ?? Number.POSITIVE_INFINITY);

/** Registers `memory_history` when the backend keeps past versions. */
export function appendHistoryTool(
    tools: MemoryTool[],
    backend: MemoryBackend,
    limits: { maxResults: number; maxContent: number },
): void {
    if (!backend.history) return;
    tools.push({
        name: TOOL_NAME,
        effect: "read",
        description:
            "Show how one memory changed: its past versions with the period each was current, newest first. " +
            "Pass `at` to get only what it said at that time. Use when a fact may have changed, or to answer " +
            "what was believed earlier.",
        inputSchema: {
            key: z.string().describe("The exact memory key."),
            at: z.string().optional().describe("ISO 8601 date, or date and time with a zone (e.g. 2026-03-01 or 2026-03-01T09:00:00Z)."),
        },
        handler: async (args) => {
            try {
                const { key, at } = args;
                if (typeof key !== "string" || !key.trim()) return failTool(TOOL_NAME, "key is required.");
                const time = at === undefined ? undefined : typeof at === "string" && ISO_TIME.test(at) ? Date.parse(at) : NaN;
                if (Number.isNaN(time)) {
                    return failTool(TOOL_NAME, "at must be an ISO 8601 date, or a date and time with a zone.");
                }
                const versions = await backend.history!(key);
                if (versions.length === 0) return ok(`No memory found for key "${key}".`);
                const wanted = time === undefined ? versions : versions.filter(validAt(time));
                if (wanted.length === 0) return ok(`No version of "${key}" is known for ${String(at)}.`);
                const shown = wanted.slice(-limits.maxResults).reverse();
                return ok([
                    `${key}: ${shown.length} of ${versions.length} version(s).`,
                    ...shown.map((v) => renderVersion(v, limits.maxContent)),
                ].join("\n"));
            } catch (err) {
                return failTool(TOOL_NAME, err);
            }
        },
    });
}
