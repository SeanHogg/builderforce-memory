import type { WorkspaceFs } from './upgrade.js';

/** An in-memory {@link WorkspaceFs} for tests: `files` is the whole folder, `writes` counts writeText calls. */
export interface MemFs extends WorkspaceFs {
  files: Map<string, string>;
  writes: string[];
  /** Throw from `move` when this returns true. */
  failMove?: (from: string, to: string) => boolean;
}

export function memFs(initial: Record<string, string> = {}): MemFs {
  const fs: MemFs = {
    files: new Map(Object.entries(initial)),
    writes: [],
    async readText(rel) {
      return fs.files.get(rel) ?? null;
    },
    async writeText(rel, text) {
      fs.writes.push(rel);
      fs.files.set(rel, text);
    },
    async list(dir) {
      const prefix = `${dir}/`;
      return [...fs.files.keys()].filter((k) => k.startsWith(prefix) && !k.slice(prefix.length).includes('/')).map((k) => k.slice(prefix.length));
    },
    async move(from, to) {
      if (fs.failMove?.(from, to)) throw new Error(`move failed: ${from}`);
      fs.files.set(to, fs.files.get(from) ?? '');
      fs.files.delete(from);
    },
    async remove(rel) {
      fs.files.delete(rel);
    },
  };
  return fs;
}
