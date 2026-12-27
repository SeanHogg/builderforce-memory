/**
 * Host-agnostic installer: register the builderforce-memory MCP server into any
 * combination of MCP-capable agents. One shared launch spec (server-spec.ts),
 * one entry per host config, idempotent and backup-safe.
 *
 * Pure-ish: all filesystem + environment access goes through injectable seams
 * so the merge logic is unit-testable without touching a real machine.
 */

import { runAsync, runSync, step, type FileSteps } from "../fileSteps.js";
import nodeFs from "node:fs";
import nodeOs from "node:os";
import nodePath from "node:path";
import { readMcpConfig, writeMcpConfig } from "@seanhogg/builderforce-mcp/config";
import { HOSTS, SERVER_KEY, findHost, type HostAdapter, type HostEnv } from "./hosts.js";
import { buildServerSpec, type ServerSpecOptions, type StdioServerSpec } from "./server-spec.js";

export interface FsLike {
    existsSync(p: string): boolean;
    readFileSync(p: string, enc: "utf8"): string;
    writeFileSync(p: string, data: string): void;
    mkdirSync(p: string, opts: { recursive: boolean }): void;
    copyFileSync(src: string, dest: string): void;
}

export type HostSelector = string[] | "auto" | "all";

export interface InstallOptions extends ServerSpecOptions {
    /**
     * Which hosts to target:
     *   - "auto" (default) — only hosts whose config file or parent dir exists.
     *   - "all"            — every known host (creates configs as needed).
     *   - string[]         — explicit host ids (see HOSTS).
     */
    hosts?: HostSelector;
    fs?: FsLike;
    hostEnv?: HostEnv;
}

export type InstallStatus = "installed" | "updated" | "skipped" | "unsupported" | "error";

export interface InstallResult {
    host: string;
    label: string;
    path: string | null;
    status: InstallStatus;
    detail?: string;
}

function defaultHostEnv(): HostEnv {
    return { homedir: nodeOs.homedir(), platform: process.platform, env: process.env };
}

export function installerFiles(fs: FsLike) {
    return {
        exists: fs.existsSync.bind(fs),
        mkdir: fs.mkdirSync.bind(fs),
        copyFile: fs.copyFileSync.bind(fs),
        writeFile: fs.writeFileSync.bind(fs),
        readFile: fs.readFileSync.bind(fs),
    };
}

export const asyncInstallerFiles = {
    ...nodeFs.promises,
    exists: (path: string) => nodeFs.promises.access(path).then(() => true, () => false),
};

type Files = ReturnType<typeof installerFiles> | typeof asyncInstallerFiles;

function* installHostConfig(fs: Files, host: HostAdapter, file: string, spec: StdioServerSpec): FileSteps<InstallStatus> {
    const present = yield* step(fs.exists(file));
    const document = present ? yield* step(fs.readFile(file, "utf8")) : "";
    const next = writeMcpConfig(document, host.id, SERVER_KEY, { transport: "stdio", ...spec });
    if (next === document) return "skipped";
    const existed = readMcpConfig(document, host.id).has(SERVER_KEY);
    if (present) yield* step(fs.copyFile(file, `${file}.bak`));
    else yield* step(fs.mkdir(nodePath.dirname(file), { recursive: true }));
    yield* step(fs.writeFile(file, next));
    return existed ? "updated" : "installed";
}

function resolveHosts(selector: HostSelector): HostAdapter[] {
    if (!Array.isArray(selector)) return HOSTS;
    return selector.map((id) => {
        const host = findHost(id);
        if (!host) throw new Error(`unknown host "${id}" (known: ${HOSTS.map((x) => x.id).join(", ")})`);
        return host;
    });
}

/**
 * Register (or refresh) the memory MCP server across the selected hosts.
 * Never throws for a single host — per-host failures are captured as
 * `status:"error"` so one bad config can't abort the rest.
 */
export function installMemoryServer(opts: InstallOptions = {}): InstallResult[] {
    return runSync(register(opts, installerFiles(opts.fs ?? nodeFs)));
}

function* register(opts: InstallOptions, fs: Files): FileSteps<InstallResult[]> {
    const hostEnv = opts.hostEnv ?? defaultHostEnv();
    const selector: HostSelector = opts.hosts ?? "auto";
    const spec = buildServerSpec({
        memoryFile: opts.memoryFile,
        readonly: opts.readonly,
        platform: opts.platform ?? hostEnv.platform,
        localBin: opts.localBin,
        version: opts.version,
    });

    const results: InstallResult[] = [];
    for (const host of resolveHosts(selector)) {
        const file = host.configPath(hostEnv);
        const base = { host: host.id, label: host.label, path: file };
        if (file === null) {
            if (selector !== "auto") results.push({ ...base, status: "unsupported", detail: "not available on this OS" });
            continue;
        }
        try {
            if (selector === "auto" && !(yield* step(fs.exists(nodePath.dirname(file)))) && !(yield* step(fs.exists(file)))) continue;
            results.push({ ...base, status: yield* installHostConfig(fs, host, file, spec) });
        } catch (err) {
            results.push({ ...base, status: "error", detail: String((err as Error).message ?? err) });
        }
    }
    return results;
}

/** Async entry point retained for callers that already await installation. */
export async function installMemoryServerWithSharedConfig(opts: InstallOptions = {}): Promise<InstallResult[]> {
    return runAsync(register(opts, opts.fs ? installerFiles(opts.fs) : asyncInstallerFiles));
}
