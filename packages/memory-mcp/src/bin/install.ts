#!/usr/bin/env node
/**
 * builderforce-memory-install — wire the memory MCP server into any MCP-capable
 * agent (Claude Code, Claude Desktop, Cursor, Windsurf, VS Code, Cline, Gemini
 * CLI, Codex CLI), not just Claude Code.
 *
 *   npx -y @seanhogg/builderforce-memory-mcp                 # via the package's other bin
 *   builderforce-memory-install                              # auto-detect installed hosts
 *   builderforce-memory-install --host=cursor,windsurf       # explicit hosts
 *   builderforce-memory-install --host=all                   # every known host
 *   builderforce-memory-install --memory-file=/path/mem.json # shared store path
 *   builderforce-memory-install --readonly                   # recall-only
 *   builderforce-memory-install --local=/abs/dist/bin/stdio.js  # dev: local bin
 *   builderforce-memory-install --npx                        # register the pinned npx form, no local runtime
 *   builderforce-memory-install --runtime-dir=/path          # where the local runtime goes
 *
 * By default the server is installed into ~/.builderforce-memory/server and hosts
 * launch `node <bin>` — no npm registry lookup at startup, so no MCP connect
 * timeout. Re-running the installer updates that runtime to this version.
 *
 * The store defaults to ~/.builderforce-memory/memory.json so every agent on
 * the machine shares one memory. Re-running is safe (idempotent + .bak backups).
 */

import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { HOSTS } from "../install/hosts.js";
import { installMemoryServerWithSharedConfig, type HostSelector } from "../install/install.js";
import { installClaudeComboAsync } from "../install/claude-hooks.js";
import { installLocalRuntimeAsync } from "../install/local-runtime.js";
import { MEMORY_FILE_ENV, resolveMemoryFileAsync } from "../install/server-spec.js";

// dist/bin/install.js → the package root's package.json (published layout).
const { version } = createRequire(import.meta.url)("../../package.json") as { version: string };

function argValue(name: string): string | undefined {
    const hit = process.argv.find((a) => a.startsWith(`--${name}=`));
    return hit ? hit.slice(name.length + 3) : undefined;
}
const hasFlag = (name: string): boolean => process.argv.includes(`--${name}`);

if (hasFlag("help") || hasFlag("h")) {
    process.stdout.write(
        [
            "builderforce-memory-install — register the memory MCP server into MCP hosts.",
            "",
            "  --host=<a,b|all>     hosts to target (default: auto-detect installed)",
            "  --memory-file=<path> JSON snapshot path (default: ~/.builderforce-memory/memory.json)",
            "  --readonly           recall-only (no remember/forget)",
            "  --local=<path>       run a locally-built stdio bin via node (dev)",
            "  --npx                register the pinned npx launch instead of a local runtime",
            "  --runtime-dir=<path> local server runtime dir (default: ~/.builderforce-memory/server)",
            "",
            "By default the server is installed into the runtime dir and hosts run `node <bin>`",
            "(no registry lookup at startup). Re-run the installer to update that runtime.",
            "",
            `Known hosts: ${HOSTS.map((h) => h.id).join(", ")}`,
            "",
        ].join("\n"),
    );
    process.exit(0);
}

const hostArg = argValue("host");
const hosts: HostSelector =
    hostArg === undefined || hostArg === "auto"
        ? "auto"
        : hostArg === "all"
          ? "all"
          : hostArg.split(",").map((s) => s.trim()).filter(Boolean);

const override = argValue("memory-file") ?? process.env[MEMORY_FILE_ENV];
let memoryFile: string;
let results;
try {
    memoryFile = override || await resolveMemoryFileAsync(process.env, undefined, {
        log: (line) => process.stderr.write(line + "\n"),
    });
    let localBin = argValue("local");
    if (!localBin && !hasFlag("npx")) {
        try {
            const runtime = await installLocalRuntimeAsync({ version, dir: argValue("runtime-dir") });
            localBin = runtime.bin;
            process.stdout.write(`✓ Local server runtime: ${runtime.dir}\n`);
        } catch (err) {
            process.stderr.write(`✗ Local server runtime: ${String((err as Error).message ?? err)} — falling back to npx\n`);
        }
    }
    results = await installMemoryServerWithSharedConfig({
        hosts,
        ...(override ? { memoryFile: override } : {}),
        readonly: hasFlag("readonly"),
        localBin,
        version,
    });
} catch (err) {
    process.stderr.write(`✗ ${String((err as Error).message ?? err)}\n`);
    process.exit(1);
}

const icon: Record<string, string> = {
    installed: "✓",
    updated: "✓",
    skipped: "•",
    unsupported: "–",
    error: "✗",
};

let wrote = 0;
for (const r of results) {
    const where = r.path ? `  ${r.path}` : "";
    const why = r.detail ? `  (${r.detail})` : "";
    process.stdout.write(`${icon[r.status] ?? "?"} ${r.label}: ${r.status}${why}${where}\n`);
    if (r.status === "installed" || r.status === "updated") wrote += 1;
}

// ── Claude Code memory combo (hooks + companion skill) ───────────────────────
// Registering the server above gives Claude Code the TOOLS; this adds the
// self-driving behaviour (SessionStart digest, contextual recall, autonomous Stop
// capture). Only for Claude Code, only when present, and skippable via --no-hooks.
const claudeResult = results.find((r) => r.host === "claude-code");
const claudePresent = claudeResult && claudeResult.status !== "unsupported" && claudeResult.status !== "error";
if (claudePresent && !hasFlag("no-hooks")) {
    try {
        const combo = await installClaudeComboAsync({
            claudeDir: path.join(os.homedir(), ".claude"),
            memoryFile: override || null,
        });
        const what = combo.addedHooks.length ? `added ${combo.addedHooks.join(", ")}` : "already current";
        process.stdout.write(`✓ Claude Code memory combo: hooks ${what}; recall + autonomous capture wired\n`);
    } catch (err) {
        process.stderr.write(`✗ Claude Code hooks: ${String((err as Error).message ?? err)}\n`);
    }
}

if (results.length === 0) {
    process.stdout.write(
        "No MCP hosts detected. Pass --host=all to write configs anyway, or --host=cursor (etc.).\n",
    );
} else {
    process.stdout.write(
        `\nDone — ${wrote} config(s) written. Store: ${memoryFile}\nRestart the agent(s) to connect. Tools: memory_recall · memory_remember · memory_get · memory_recall_by_tag · memory_history · memory_forget · memory_compact · memory_restore\n`,
    );
}
