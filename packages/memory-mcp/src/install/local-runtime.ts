/**
 * Local server runtime: install the published MCP server (+ runtime peers) into
 * `~/.builderforce-memory/server` once, so hosts launch `node <bin>` directly.
 * No npx → no npm registry lookup at startup → no MCP connect timeout.
 *
 * All process/filesystem access goes through injectable seams (like install.ts's
 * `FsLike`) so the logic is unit-testable without npm or a real machine.
 */

import nodeFs from "node:fs";
import nodeOs from "node:os";
import nodePath from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { runAsync, runSync, step, type FileSteps } from "../fileSteps.js";
import { asyncInstallerFiles } from "./install.js";
import { CANONICAL_MEMORY_SEGMENTS, MCP_PACKAGE, RUNTIME_PEERS } from "./server-spec.js";

/** This package's `bin["builderforce-memory-mcp"]`, relative to the package root. */
export const MCP_BIN_RELATIVE = "dist/bin/stdio.js";

export interface RuntimeFsLike {
    existsSync(p: string): boolean;
    writeFileSync(p: string, data: string): void;
    mkdirSync(p: string, opts: { recursive: boolean }): void;
}

export interface RunResult {
    status: number | null;
    stdout: string;
    stderr: string;
    error?: Error;
}

export type RunFn = (command: string, args: string[], options: { cwd: string; shell: boolean }) => RunResult;

export interface InstallLocalRuntimeOptions {
    /** Published version of the MCP package to install. */
    version: string;
    /** Install directory. Defaults to {@link defaultRuntimeDir}. */
    dir?: string;
    platform?: NodeJS.Platform;
    fs?: RuntimeFsLike;
    run?: RunFn;
}

/** Next to the canonical store: `~/.builderforce-memory/server`. */
export function defaultRuntimeDir(homedir: string = nodeOs.homedir()): string {
    return nodePath.join(homedir, CANONICAL_MEMORY_SEGMENTS[0], "server");
}

/** The stdio bin inside an installed runtime directory. */
export function runtimeBinPath(dir: string): string {
    return nodePath.join(dir, "node_modules", ...MCP_PACKAGE.split("/"), ...MCP_BIN_RELATIVE.split("/"));
}

type InstallerRunner = (
    command: string, args: string[], options: { cwd: string; shell: boolean; encoding: "utf8" },
) => RunResult | Promise<RunResult>;

function runNpm(command: string, args: string[], options: Parameters<RunFn>[2]): Promise<RunResult> {
    return new Promise((resolve, reject) => {
        const child = spawn(command, args, { ...options, stdio: ["ignore", "ignore", "pipe"] });
        let stderr = "";
        child.stderr.setEncoding("utf8");
        child.stderr.on("data", (text: string) => { stderr = (stderr + text).slice(-16384); });
        child.once("error", reject);
        child.once("close", status => resolve({ status, stdout: "", stderr }));
    });
}

function tail(text: string, lines = 20): string {
    return text.trim().split(/\r?\n/).slice(-lines).join("\n");
}

/**
 * Install (or update) the server runtime. Throws, naming the exit status and the
 * stderr tail, when npm fails or the bin is missing afterwards.
 */
export function installLocalRuntime(opts: InstallLocalRuntimeOptions): { dir: string; bin: string } {
    const fs = opts.fs ?? nodeFs;
    return runSync(installRuntime(opts, {
        mkdir: fs.mkdirSync.bind(fs), writeFile: fs.writeFileSync.bind(fs), exists: fs.existsSync.bind(fs),
    }, opts.run ?? spawnSync));
}

export function installLocalRuntimeAsync(opts: Pick<InstallLocalRuntimeOptions, "dir" | "version">) {
    return runAsync(installRuntime(opts, asyncInstallerFiles, runNpm));
}

function* installRuntime(
    opts: InstallLocalRuntimeOptions,
    fs: Pick<typeof asyncInstallerFiles, "mkdir" | "writeFile" | "exists"> | {
        mkdir: RuntimeFsLike["mkdirSync"]; writeFile: RuntimeFsLike["writeFileSync"]; exists: RuntimeFsLike["existsSync"];
    },
    run: InstallerRunner,
): FileSteps<{ dir: string; bin: string }> {
    const platform = opts.platform ?? process.platform;
    const dir = opts.dir ?? defaultRuntimeDir();

    yield* step(fs.mkdir(dir, { recursive: true }));
    const manifest = nodePath.join(dir, "package.json");
    if (!(yield* step(fs.exists(manifest)))) {
        yield* step(fs.writeFile(manifest, `${JSON.stringify({ name: "builderforce-memory-runtime", private: true }, null, 2)}\n`));
    }

    const win = platform === "win32";
    const args = ["install", "--no-audit", "--no-fund", "--omit=dev", `${MCP_PACKAGE}@${opts.version}`, ...RUNTIME_PEERS];
    const result = yield* step(run(win ? "npm.cmd" : "npm", args, { cwd: dir, shell: win, encoding: "utf8" }));
    if (result.error || result.status !== 0) {
        const why = result.error ? `${result.error.message} ` : "";
        throw new Error(`npm install failed (status ${result.status}) ${why}in ${dir}\n${tail(result.stderr ?? "")}`.trimEnd());
    }

    const bin = runtimeBinPath(dir);
    if (!(yield* step(fs.exists(bin)))) throw new Error(`npm install succeeded but the server bin is missing: ${bin}`);
    return { dir, bin };
}
