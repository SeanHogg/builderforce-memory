/**
 * src/workspace/upgrade.test.ts — v1 → v2 migration through an in-memory WorkspaceFs.
 */

import { memFs } from './memFs.test-util.js';
import { MANIFEST_FILE, serializeManifest, WORKSPACE_MANIFEST } from './manifest.js';
import { MANIFEST_MIGRATIONS, planUpgrade, upgradeWorkspace } from './upgrade.js';

const v1Folder = (): Record<string, string> => ({
  'memory/2026-01-01.md': 'day one\n',
  'memory/2026-01-02.md': 'day two\n',
  'memory/notes.md': 'not a dated note\n',
  'memory/team-memory.json': '{"a":1}',
  'memory/.gitkeep': '',
  'rules.md': 'keep me',
});

describe('planUpgrade', () => {
  it('plans nothing when already at the target', () => {
    expect(planUpgrade(2)).toEqual({ from: 2, to: 2, steps: [], newer: false });
  });

  it('flags a newer folder and plans nothing', () => {
    expect(planUpgrade(3)).toEqual({ from: 3, to: 2, steps: [], newer: true });
  });

  it('chains the migration steps from v1', () => {
    const plan = planUpgrade(1);
    expect(plan).toMatchObject({ from: 1, to: 2, newer: false });
    expect(plan.steps).toEqual([...MANIFEST_MIGRATIONS[0]!.steps]);
  });

  it('throws when a migration is missing rather than skipping layout changes', () => {
    expect(() => planUpgrade(1, { version: 9, entries: {} })).toThrow(/v2/);
  });
});

describe('upgradeWorkspace', () => {
  it('migrates a v1 folder to the v2 layout and stamps the manifest', async () => {
    const fs = memFs(v1Folder());
    const result = await upgradeWorkspace(fs);
    expect(result.from).toBe(1);
    expect(result.to).toBe(2);
    expect(fs.files.get('memory/session/2026-01-01.md')).toBe('day one\n');
    expect(fs.files.get('memory/session/2026-01-02.md')).toBe('day two\n');
    expect(fs.files.get('memory/session/team-memory.json')).toBe('{"a":1}');
    expect(fs.files.has('memory/2026-01-01.md')).toBe(false);
    expect(fs.files.has('memory/team-memory.json')).toBe(false);
    expect(fs.files.has('memory/.gitkeep')).toBe(false);
    expect(fs.files.get('memory/notes.md')).toBe('not a dated note\n');
    expect(fs.files.get('rules.md')).toBe('keep me');
    expect(fs.files.get(MANIFEST_FILE)).toBe(serializeManifest(WORKSPACE_MANIFEST));
    expect(result.applied.length).toBe(3);
  });

  it('stamps a folder that had no manifest and nothing to move', async () => {
    const fs = memFs({ 'rules.md': 'x' });
    const result = await upgradeWorkspace(fs);
    expect(result.applied).toEqual([]);
    expect(fs.files.get(MANIFEST_FILE)).toBe(serializeManifest());
  });

  it('appends a colliding dated note instead of overwriting the target', async () => {
    const fs = memFs({ 'memory/2026-01-01.md': 'old line\n', 'memory/session/2026-01-01.md': 'session line' });
    await upgradeWorkspace(fs);
    expect(fs.files.get('memory/session/2026-01-01.md')).toBe('session line\nold line\n');
    expect(fs.files.has('memory/2026-01-01.md')).toBe(false);
  });

  it('never overwrites a colliding non-markdown file', async () => {
    const fs = memFs({ 'memory/team-memory.json': '{"old":1}', 'memory/session/team-memory.json': '{"new":1}' });
    await upgradeWorkspace(fs);
    expect(fs.files.get('memory/session/team-memory.json')).toBe('{"new":1}');
    expect(fs.files.get('memory/team-memory.json')).toBe('{"old":1}');
  });

  it('is idempotent: a second run plans no steps and writes nothing', async () => {
    const fs = memFs(v1Folder());
    await upgradeWorkspace(fs);
    const before = new Map(fs.files);
    fs.writes.length = 0;
    const second = await upgradeWorkspace(fs);
    expect(second.steps).toEqual([]);
    expect(second.applied).toEqual([]);
    expect(fs.writes).toEqual([]);
    expect(fs.files).toEqual(before);
  });

  it('leaves a folder written by a newer release untouched', async () => {
    const newer = JSON.stringify({ version: 7, entries: {} });
    const fs = memFs({ [MANIFEST_FILE]: newer, 'memory/2026-01-01.md': 'x' });
    const result = await upgradeWorkspace(fs);
    expect(result.newer).toBe(true);
    expect(result.applied).toEqual([]);
    expect(fs.writes).toEqual([]);
    expect(fs.files.get(MANIFEST_FILE)).toBe(newer);
    expect(fs.files.has('memory/2026-01-01.md')).toBe(true);
  });

  it('regression: a failing step propagates and leaves the manifest unstamped', async () => {
    const fs = memFs(v1Folder());
    fs.failMove = (from) => from === 'memory/team-memory.json';
    await expect(upgradeWorkspace(fs)).rejects.toThrow(/move failed/);
    expect(fs.files.has(MANIFEST_FILE)).toBe(false);
    // The retry (once the fault clears) finishes the job.
    fs.failMove = undefined;
    await upgradeWorkspace(fs);
    expect(fs.files.get('memory/session/team-memory.json')).toBe('{"a":1}');
    expect(fs.files.get(MANIFEST_FILE)).toBe(serializeManifest());
  });
});
