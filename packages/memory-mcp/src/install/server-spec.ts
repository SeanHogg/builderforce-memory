/**
 * The canonical stdio launch spec for the builderforce-memory MCP server.
 *
 * Every host (Claude Code, Cursor, Windsurf, VS Code, Cline, Gemini/Codex CLI,
 * Claude Desktop) registers the SAME server — only the surrounding config
 * file/shape differs. This module is the single source of truth for HOW the
 * server is launched, so the per-host adapters never re-derive the command.
 */

import { step, runSync, runAsync, type FileSteps } from "../fileSteps.js";
import nodeFs from "node:fs";
import nodeOs from "node:os";
import nodePath from "node:path";

export interface StdioServerSpec {
    command: string;
    args: string[];
    env?: Record<string, string>;
}

/**
 * The snapshot path override every reader and writer honours first.
 *
 * ONE resolver ({@link resolveMemoryFile}) serves the installer, both server bins
 * and the Claude Code hook script (which inlines the same rules — see
 * `bfmemHookSource`) — a memory file the writer and the reader disagree about is
 * memory that silently disappears.
 */
export const MEMORY_FILE_ENV = "BUILDERFORCE_MEMORY_FILE";

/** The canonical per-machine store, relative to the home directory. */
export const CANONICAL_MEMORY_SEGMENTS = [".builderforce-memory", "memory.json"] as const;

/**
 * Where earlier installers put the store (`~/.claude/builderforce-memory/memory.json`).
 * Imported on first use when there is no canonical snapshot.
 */
export const LEGACY_MEMORY_SEGMENTS = [".claude", "builderforce-memory", "memory.json"] as const;

/** The default JSON snapshot path: ONE store per machine, shared by every MCP host. */
export function defaultMemoryFile(homedir: string = nodeOs.homedir()): string {
    return nodePath.join(homedir, ...CANONICAL_MEMORY_SEGMENTS);
}

/** Every location a store may live in, canonical first. */
export function memoryFileCandidates(homedir: string = nodeOs.homedir()): [canonical: string, legacy: string] {
    return [defaultMemoryFile(homedir), nodePath.join(homedir, ...LEGACY_MEMORY_SEGMENTS)];
}

export interface ResolveMemoryFileOptions {
    log?: (line: string) => void;
}

// The hook embeds these functions, so their runtime dependencies are arguments.
export function syncMigrationFiles(fs: typeof nodeFs) {
    const { cpSync: copy, lstatSync: stat } = fs;
    return {
        stat: fs.statSync, mkdir: fs.mkdirSync, mkdtemp: fs.mkdtempSync,
        copyFile: fs.copyFileSync, link: fs.linkSync, lstat: fs.lstatSync,
        copyEpisodes: (from: string, to: string) => copy(from, to, {
            recursive: true, force: false, filter: source => !stat(source).isSymbolicLink(),
        }),
        rm: fs.rmSync,
    };
}

export function* migration(
    fs: ReturnType<typeof syncMigrationFiles> | typeof asyncMigrationFiles,
    path: typeof nodePath,
    canonical: string,
    legacy: string,
    step: typeof import("../fileSteps.js").step,
    log?: (line: string) => void,
): FileSteps<string> {
    function* fileStat(file: string) {
        try {
            const stat = yield* step(fs.stat(file));
            if (!stat.isFile()) throw new Error("Memory snapshot path is not a file: " + file);
            return stat;
        } catch (error) {
            if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
            throw error;
        }
    }

    const parent = path.dirname(canonical);
    const legacyParent = path.dirname(legacy);
    const canonicalExperience = path.join(parent, "experience.json");
    const legacyExperience = path.join(legacyParent, "experience.json");
    const current = yield* fileStat(canonical);
    const prior = !current || log ? yield* fileStat(legacy) : undefined;
    const importSnapshot = !current && !!prior;
    const importExperience = !(yield* fileStat(canonicalExperience)) && !!(yield* fileStat(legacyExperience));
    if (current && log && prior && prior.mtimeMs > current.mtimeMs) {
        log("[builderforce-memory] Using " + canonical + ". A newer legacy snapshot is available at " + legacy + ".");
    }
    if (!importSnapshot && !importExperience) return canonical;

    yield* step(fs.mkdir(parent, { recursive: true, mode: 0o700 }));
    const staged = yield* step(fs.mkdtemp(path.join(parent, ".memory-import-")));
    const stagedSnapshot = path.join(staged, "snapshot");
    const stagedArchive = path.join(staged, "archive");
    const stagedExperience = path.join(staged, "experience");
    const archiveOf = (snapshot: string) => snapshot.replace(/\.json$/i, "") + ".archive.json";
    function* publish(from: string, to: string): FileSteps<boolean> {
        try {
            yield* step(fs.link(from, to));
            return true;
        } catch (error) {
            if ((error as NodeJS.ErrnoException).code === "EEXIST" && (yield* fileStat(to))) return false;
            throw error;
        }
    };

    try {
        // Stage complete files in the destination filesystem. Link publishes each
        // file atomically with no replacement if another process imported first.
        if (importSnapshot) {
            yield* step(fs.copyFile(legacy, stagedSnapshot));
            const legacyArchive = archiveOf(legacy);
            if ((yield* fileStat(legacyArchive)) && !(yield* fileStat(canonical))) {
                yield* step(fs.copyFile(legacyArchive, stagedArchive));
                yield* publish(stagedArchive, archiveOf(canonical));
            }
            if (yield* publish(stagedSnapshot, canonical)) {
                log?.("[builderforce-memory] Imported " + legacy + " into " + canonical + ".");
            }
        }
        if (importExperience) {
            yield* step(fs.copyFile(legacyExperience, stagedExperience));
            const episodes = path.join(legacyParent, "episodes");
            let directory = false;
            try { directory = (yield* step(fs.lstat(episodes))).isDirectory(); }
            catch (error) {
                if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
            }
            if (directory) yield* step(fs.copyEpisodes(episodes, path.join(parent, "episodes")));
            if (yield* publish(stagedExperience, canonicalExperience)) {
                log?.("[builderforce-memory] Imported " + legacyExperience + " into " + canonicalExperience + ".");
            }
        }
        return canonical;
    } finally {
        yield* step(fs.rm(staged, { recursive: true, force: true }));
    }
}

export function migrateMemorySnapshot(fs: typeof nodeFs, path: typeof nodePath, canonical: string, legacy: string, log?: (line: string) => void) {
    return runSync(migration(syncMigrationFiles(fs), path, canonical, legacy, step, log));
}

const asyncMigrationFiles = {
    ...nodeFs.promises,
    copyEpisodes(from: string, to: string) {
        return nodeFs.promises.cp(from, to, {
            recursive: true, force: false,
            filter: async source => !(await nodeFs.promises.lstat(source)).isSymbolicLink(),
        });
    },
};

export async function resolveMemoryFileAsync(
    env: Record<string, string | undefined> = process.env,
    homedir?: string,
    opts: ResolveMemoryFileOptions = {},
): Promise<string> {
    const explicit = env[MEMORY_FILE_ENV];
    if (explicit) return explicit;
    const [canonical, legacy] = memoryFileCandidates(homedir);
    return runAsync(migration(asyncMigrationFiles, nodePath, canonical, legacy, step, opts.log));
}

/** Resolve an explicit override or the canonical default, importing legacy data once. */
export function resolveMemoryFile(
    env: Record<string, string | undefined> = process.env,
    homedir?: string,
    opts: ResolveMemoryFileOptions = {},
): string {
    const explicit = env[MEMORY_FILE_ENV];
    if (explicit) return explicit;
    const [canonical, legacy] = memoryFileCandidates(homedir);
    return migrateMemorySnapshot(nodeFs, nodePath, canonical, legacy, opts.log);
}

export interface ServerSpecOptions {
    /** Absolute path to the JSON snapshot that makes memory survive restarts. */
    memoryFile?: string;
    /** Register read-only (disables the remember/forget tools). */
    readonly?: boolean;
    /** Platform to target (command wrapping). Defaults to `process.platform`. */
    platform?: NodeJS.Platform;
    /**
     * Run a locally-built stdio bin via `node <path>` instead of the published
     * package via `npx` — for development against a checkout.
     */
    localBin?: string;
    /**
     * Pins the published package (`name@version`) and adds `--prefer-offline`, so
     * npx starts from its cache instead of querying the npm registry on every
     * launch (the registry round-trip is what blew the 30 s MCP connect timeout).
     * Ignored when `localBin` is set.
     */
    version?: string;
}

/** Published package + bin. The bin name matches the unscoped package name. */
export const MCP_PACKAGE = "@seanhogg/builderforce-memory-mcp";
export const MCP_BIN = "builderforce-memory-mcp";

/**
 * Runtime peers the stdio bin loads on demand. They are OPTIONAL peers of the
 * MCP package (so a custom-backend / HTTP-thin-client consumer needn't install
 * them), which means `npx` will NOT auto-pull them — the stdio launch lists
 * them explicitly. `-engine` arrives as `-memory`'s required peer; listed too
 * for determinism.
 */
export const RUNTIME_PEERS = [
    "@seanhogg/builderforce-memory",
    "@seanhogg/builderforce-memory-engine",
    "fake-indexeddb",
];

function specEnv(opts: ServerSpecOptions): Record<string, string> | undefined {
    const env: Record<string, string> = {};
    if (opts.memoryFile) env["BUILDERFORCE_MEMORY_FILE"] = opts.memoryFile;
    if (opts.readonly) env["BUILDERFORCE_MEMORY_READONLY"] = "1";
    return Object.keys(env).length > 0 ? env : undefined;
}

/**
 * Build the stdio launch spec. On Windows `npx` is a `.cmd` shim that an MCP
 * launcher must invoke through `cmd`; `node` + a local path needs no shell.
 *
 * With `version` the npx form is pinned and `--prefer-offline`. Without it the
 * args are unchanged: `--prefer-offline` on an unpinned spec would freeze the
 * install on whatever the cache first resolved.
 */
export function buildServerSpec(opts: ServerSpecOptions = {}): StdioServerSpec {
    const platform = opts.platform ?? process.platform;
    const env = specEnv(opts);

    if (opts.localBin) {
        return { command: "node", args: [opts.localBin], ...(env ? { env } : {}) };
    }

    const peerArgs = RUNTIME_PEERS.flatMap((p) => ["-p", p]);
    const npxArgs = opts.version
        ? ["--prefer-offline", "-y", "-p", `${MCP_PACKAGE}@${opts.version}`, ...peerArgs, MCP_BIN]
        : ["-y", "-p", MCP_PACKAGE, ...peerArgs, MCP_BIN];

    if (platform === "win32") {
        return { command: "cmd", args: ["/c", "npx", ...npxArgs], ...(env ? { env } : {}) };
    }
    return { command: "npx", args: npxArgs, ...(env ? { env } : {}) };
}
