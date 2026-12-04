/**
 * src/workspace/manifest.test.ts — the manifest helpers and the pinned v2 layout.
 */

import {
  entryKind,
  machineLocalEntries,
  readManifestVersion,
  serializeManifest,
  WORKSPACE_MANIFEST,
} from './manifest.js';

describe('entryKind', () => {
  it('classifies long-term memory as committed and session memory as machine-local (longest prefix wins)', () => {
    expect(entryKind('memory/long-term/a.md')).toBe('committed');
    expect(entryKind('memory/session/2026-01-01.md')).toBe('machine-local');
  });

  it('matches directories, exact files and the *.lock suffix glob at any depth', () => {
    expect(entryKind('rules/style.md')).toBe('committed');
    expect(entryKind('rules.md')).toBe('committed');
    expect(entryKind('cache/x/y.bin')).toBe('machine-local');
    expect(entryKind('pnpm.lock')).toBe('machine-local');
    expect(entryKind('index/deep/build.lock')).toBe('machine-local');
  });

  it('does not match a sibling that merely shares a prefix, and returns undefined for unknown paths', () => {
    expect(entryKind('cachey/x')).toBeUndefined();
    expect(entryKind('unknown.txt')).toBeUndefined();
    expect(entryKind('')).toBeUndefined();
  });

  it('normalizes ./ and backslashes', () => {
    expect(entryKind('./memory\\session\\x.md')).toBe('machine-local');
  });
});

describe('machineLocalEntries', () => {
  it('is sorted and contains only machine-local entries', () => {
    const list = machineLocalEntries();
    expect(list).toEqual([...list].sort());
    expect(list).toContain('memory/session/');
    expect(list).toContain('*.lock');
    expect(list).not.toContain('memory/long-term/');
    expect(machineLocalEntries()).toEqual(list);
  });
});

describe('serializeManifest', () => {
  it('is deterministic, sorted, newline-terminated pretty JSON', () => {
    const a = serializeManifest();
    expect(serializeManifest(WORKSPACE_MANIFEST)).toBe(a);
    expect(a.endsWith('}\n')).toBe(true);
    const parsed = JSON.parse(a) as { version: number; entries: Record<string, string> };
    expect(parsed.version).toBe(2);
    expect(Object.keys(parsed.entries)).toEqual(Object.keys(parsed.entries).sort());
  });

  it('does not depend on the insertion order of entries', () => {
    const x = serializeManifest({ version: 3, entries: { b: 'committed', a: 'machine-local' } });
    const y = serializeManifest({ version: 3, entries: { a: 'machine-local', b: 'committed' } });
    expect(x).toBe(y);
  });
});

describe('readManifestVersion', () => {
  it('reads a valid version', () => {
    expect(readManifestVersion('{"version":2}')).toBe(2);
    expect(readManifestVersion(serializeManifest())).toBe(2);
  });

  it('treats null, garbage and a missing/invalid version as v1', () => {
    expect(readManifestVersion(null)).toBe(1);
    expect(readManifestVersion('not json')).toBe(1);
    expect(readManifestVersion('{}')).toBe(1);
    expect(readManifestVersion('null')).toBe(1);
    expect(readManifestVersion('{"version":"2"}')).toBe(1);
    expect(readManifestVersion('{"version":0}')).toBe(1);
    expect(readManifestVersion('{"version":1.5}')).toBe(1);
  });
});

describe('regression: manifest v2 layout is pinned', () => {
  it('pins the version and every entry — a layout change needs a new version, a migration and a deliberate update here', () => {
    expect(WORKSPACE_MANIFEST.version).toBe(2);
    expect(WORKSPACE_MANIFEST.entries).toEqual({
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
    });
  });
});
