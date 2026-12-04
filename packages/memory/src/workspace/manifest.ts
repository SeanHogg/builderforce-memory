/**
 * The `.builderforce/` workspace MANIFEST — the versioned layout of a repo's `.builderforce/` folder.
 *
 * Every repo gets a `.builderforce/` folder (rules, hooks, designs, architecture, memory…). The manifest
 * says which layout version the folder follows and classifies every entry as `committed` (shared through
 * git) or `machine-local` (git-ignored). This release publishes {@link WORKSPACE_MANIFEST}; a folder
 * written by an older layout is brought forward by `upgradeWorkspace` (`upgrade.ts`).
 *
 * Changing an entry below IS a layout change: bump `version`, add a `ManifestMigration`, and update the
 * pinned snapshot test (`regression: manifest v2 layout is pinned`).
 *
 * Pure: no `node:*`, no I/O.
 */

export type EntryKind = 'committed' | 'machine-local';

export interface WorkspaceManifest {
  readonly version: number;
  /** Paths relative to `.builderforce/`, POSIX. A trailing `/` is a directory; `*.ext` matches any file with that suffix. */
  readonly entries: Readonly<Record<string, EntryKind>>;
}

/** Lives at `.builderforce/manifest.json`. */
export const MANIFEST_FILE = 'manifest.json';
/** SHORT-TERM memory: per run/session notes. Machine-local. */
export const MEMORY_SESSION_DIR = 'memory/session';
/** LONG-TERM memory: committed artifacts, written when a run's transcript is compacted or a person consolidates. */
export const MEMORY_LONG_TERM_DIR = 'memory/long-term';

/** The layout this release publishes. */
export const WORKSPACE_MANIFEST: WorkspaceManifest = {
  version: 2,
  entries: {
    'manifest.json': 'committed',
    'rules.md': 'committed',
    'rules/': 'committed',
    'hooks.json': 'committed',
    'design/': 'committed',
    'personas/': 'committed',
    'methodology/': 'committed',
    'context.yaml': 'committed',
    'architecture.md': 'committed',
    'project-map.md': 'committed',
    'README.md': 'committed',
    'builderforce.json': 'committed',
    'project.json': 'committed',
    'delta.json': 'committed',
    'partitions.json': 'committed',
    'ignore': 'committed',
    'notes/': 'committed',
    'memory/long-term/': 'committed',

    'cache/': 'machine-local',
    'logs/': 'machine-local',
    'diagnostics/': 'machine-local',
    'knowledge/': 'machine-local',
    'index/': 'machine-local',
    'code-analysis/': 'machine-local',
    'traces/': 'machine-local',
    'sessions/': 'machine-local',
    'worktrees/': 'machine-local',
    'memory/session/': 'machine-local',
    'facts-published.json': 'machine-local',
    'facts-retained.json': 'machine-local',
    'research-cache.json': 'machine-local',
    'scan.json': 'machine-local',
    'symbols.json': 'machine-local',
    '*.lock': 'machine-local',
  },
};

function normalize(rel: string): string {
  return rel.trim().replace(/\\/g, '/').replace(/\/{2,}/g, '/').replace(/^(\.\/)+/, '').replace(/^\//, '');
}

/** Machine-local entries, sorted — the stable order a `.gitignore` is generated in. */
export function machineLocalEntries(m: WorkspaceManifest = WORKSPACE_MANIFEST): string[] {
  return Object.keys(m.entries).filter((k) => m.entries[k] === 'machine-local').sort();
}

function matches(entry: string, path: string): boolean {
  if (entry.endsWith('/')) return path === entry.slice(0, -1) || path.startsWith(entry);
  if (entry.startsWith('*')) return path.slice(path.lastIndexOf('/') + 1).endsWith(entry.slice(1));
  return path === entry;
}

/** The kind of a path under `.builderforce/` — the LONGEST matching entry wins; `undefined` when none matches. */
export function entryKind(relPath: string, m: WorkspaceManifest = WORKSPACE_MANIFEST): EntryKind | undefined {
  const path = normalize(relPath);
  if (!path) return undefined;
  let best: string | undefined;
  for (const entry of Object.keys(m.entries)) {
    if (matches(entry, path) && (best === undefined || entry.length > best.length)) best = entry;
  }
  return best === undefined ? undefined : m.entries[best];
}

/** Pretty JSON `{version, entries}` + newline, entry keys sorted — byte-identical for the same manifest. */
export function serializeManifest(m: WorkspaceManifest = WORKSPACE_MANIFEST): string {
  const entries: Record<string, EntryKind> = {};
  for (const k of Object.keys(m.entries).sort()) entries[k] = m.entries[k]!;
  return `${JSON.stringify({ version: m.version, entries }, null, 2)}\n`;
}

/** The layout version recorded in a `manifest.json`. A missing or unreadable one is v1: folders created before manifests existed. */
export function readManifestVersion(raw: string | null): number {
  if (raw === null) return 1;
  try {
    const v = (JSON.parse(raw) as { version?: unknown } | null)?.version;
    return typeof v === 'number' && Number.isInteger(v) && v >= 1 ? v : 1;
  } catch {
    return 1;
  }
}
