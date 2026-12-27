/**
 * A JSON file several processes share — the durable tier of every local store here.
 *
 * Each MCP client spawns its own server, and other tools (the BuilderForce VS Code
 * extension's compactor, Synapse) rewrite the same files directly. So a store never
 * trusts its in-memory copy blindly: before each operation it asks
 * {@link SharedJsonFile.readIfChanged}, which re-reads the file only when it changed
 * underneath this process.
 *
 * The loop guard is the stamp recorded immediately AFTER each of our own writes: the
 * next check stats the file, sees the same mtime+size, and returns without reading a
 * byte. A stat per call is the entire steady-state cost.
 *
 * Every overwrite first rotates the previous file into `<file>.bak.1` (shifting
 * `.bak.1`→`.bak.2`→`.bak.3`, the oldest dropping off), so the last
 * {@link DEFAULT_BACKUPS} versions of a shared store are always recoverable — a
 * bad rewrite (from any process) is never the only copy.
 */

import { runAsync, runSync, step, type FileSteps } from "../fileSteps.js";

export type SharedFileFs = {
    readFileSync(path: string, enc: "utf8"): string;
    writeFileSync(path: string, data: string): void;
    /** When present, writes land atomically (temp file + rename). */
    renameSync?(from: string, to: string): void;
    unlinkSync?(path: string): void;
    /** Used to snapshot the current file into a backup before an overwrite. */
    copyFileSync?(from: string, to: string): void;
    existsSync(path: string): boolean;
    statSync(path: string): { mtimeMs: number; size: number };
    statSync(path: string, options: { throwIfNoEntry: false }): { mtimeMs: number; size: number } | undefined;
};

/** Identity of the file as this process last left it. */
interface FileStamp {
    mtimeMs: number;
    size: number;
    /** Digest of the exact bytes — settles the case where a file is touched but unchanged. */
    hash: string;
}

/**
 * FNV-1a over the file text. Non-cryptographic on purpose: this only has to separate
 * "someone rewrote the file" from "the mtime moved but the bytes are ours", and
 * node:crypto is deliberately not imported (these modules stay bundleable for the
 * browser, where the disk path is never taken).
 */
export function contentHash(text: string): string {
    let h = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) {
        h ^= text.charCodeAt(i);
        h = Math.imul(h, 0x01000193);
    }
    return (h >>> 0).toString(16);
}

/** A changed file's text, and the call that marks it as absorbed. */
export interface ChangedFile {
    text: string;
    /**
     * Call once the text was parsed and applied. Not calling it (a half-written file
     * that failed to parse) leaves the stamp alone, so the next check reads again.
     */
    accept(): void;
}

/** Rotating backups kept beside a shared file by default (`.bak.1` newest … `.bak.3`). */
export const DEFAULT_BACKUPS = 3;

/** The path of the `n`-th backup of `file` (1 = newest). */
export function backupFile(file: string, n: number): string {
    return `${file}.bak.${n}`;
}

export interface SharedJsonFileOptions {
    /** Rotating backups to keep before each overwrite. Default {@link DEFAULT_BACKUPS}; 0 disables. */
    backups?: number;
}

type AsyncFiles = Pick<typeof import("node:fs/promises"), "readFile" | "writeFile" | "rename" | "unlink" | "copyFile"> & {
    stat(path: string): Promise<{ mtimeMs: number; size: number }>;
};

export class SharedJsonFile {
    /** How the file looked when this process last wrote or absorbed it. */
    private stamp: FileStamp | null = null;
    private readonly backups: number;

    constructor(
        readonly path: string,
        private readonly fs: SharedFileFs,
        opts: SharedJsonFileOptions = {},
    ) {
        this.backups = Math.max(0, Math.floor(opts.backups ?? DEFAULT_BACKUPS));
    }

    readIfChanged(): ChangedFile | null {
        return runSync(this.read(this.syncIO()));
    }

    readIfChangedAsync(fs: AsyncFiles): Promise<ChangedFile | null> {
        return runAsync(this.read(fs));
    }

    private syncIO() {
        const fs = this.fs;
        const stat = fs.statSync.bind(fs);
        return {
            stat: (path: string) => stat(path, { throwIfNoEntry: false }),
            readFile: fs.readFileSync.bind(fs),
            writeFile: fs.writeFileSync.bind(fs),
            rename: fs.renameSync?.bind(fs),
            unlink: fs.unlinkSync?.bind(fs),
            copyFile: fs.copyFileSync?.bind(fs),
        };
    }

    private *read(io: AsyncFiles | ReturnType<SharedJsonFile["syncIO"]>): FileSteps<ChangedFile | null> {
        try {
            const st = yield* step(io.stat(this.path));
            if (!st || (this.stamp && st.mtimeMs === this.stamp.mtimeMs && st.size === this.stamp.size)) return null;
            const text = yield* step(io.readFile(this.path, "utf8"));
            const hash = contentHash(text);
            const accept = () => { this.stamp = { mtimeMs: st.mtimeMs, size: st.size, hash }; };
            if (this.stamp && hash === this.stamp.hash) {
                accept();
                return null;
            }
            return { text, accept };
        } catch {
            return null;
        }
    }

    /**
     * Write, and stamp our own write so the next check does not read it back as foreign.
     *
     * Atomic where the filesystem allows: the text goes to a sibling temp file that is
     * then renamed over the target, so a crash mid-write leaves the previous complete
     * file, never a truncated one (which would read as empty and be overwritten by the
     * next write). If the rename is refused (Windows, while another process holds the
     * file open), the write falls back to writing in place.
     */
    write(text: string): void {
        runSync(this.save(this.syncIO(), text));
    }

    writeAsync(fs: AsyncFiles, text: string): Promise<void> {
        return runAsync(this.save(fs, text));
    }

    private *save(io: AsyncFiles | ReturnType<SharedJsonFile["syncIO"]>, text: string): FileSteps<void> {
        if (this.backups) {
            try {
                if (yield* step(io.stat(this.path))) {
                    for (let i = this.backups; i > 0; i--) {
                        const from = i === 1 ? this.path : backupFile(this.path, i - 1);
                        const to = backupFile(this.path, i);
                        if (i > 1) {
                            try { if (!(yield* step(io.stat(from)))) continue; }
                            catch (error) {
                                if ((error as { code?: string })?.code === "ENOENT") continue;
                                throw error;
                            }
                        }
                        if (i > 1 && io.rename) yield* step(io.rename(from, to));
                        else if (io.copyFile) yield* step(io.copyFile(from, to));
                        else yield* step(io.writeFile(to, yield* step(io.readFile(from, "utf8"))));
                    }
                }
            } catch { /* Backup failures must not prevent a save. */ }
        }
        let written = false;
        if (io.rename) {
            const tmp = `${this.path}.${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}.tmp`;
            try {
                yield* step(io.writeFile(tmp, text));
                yield* step(io.rename(tmp, this.path));
                written = true;
            } catch {
                try { yield* step(io.unlink?.(tmp)); } catch { /* best effort */ }
            }
        }
        if (!written) yield* step(io.writeFile(this.path, text));
        try {
            const st = yield* step(io.stat(this.path));
            this.stamp = st ? { mtimeMs: st.mtimeMs, size: st.size, hash: contentHash(text) } : null;
        } catch {
            this.stamp = null;
        }
    }
}
