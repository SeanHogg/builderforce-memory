/**
 * Workspace upgrade — bring a `.builderforce/` folder forward to the layout a manifest describes.
 *
 * Migrations are DATA ({@link MANIFEST_MIGRATIONS}); {@link planUpgrade} chains them and
 * {@link upgradeWorkspace} applies the plan through an injected {@link WorkspaceFs}. Rules:
 *
 *   - a folder written by a NEWER release is never touched;
 *   - nothing is ever overwritten: a moved markdown file whose target exists is APPENDED to it
 *     (session notes are append-only), any other colliding file leaves the target as is and the source in place;
 *   - `manifest.json` is written LAST, only after every step succeeded — a failure leaves the folder
 *     unstamped so the next run retries;
 *   - idempotent: a second run plans no steps and writes nothing.
 *
 * Pure: no `node:*`, no I/O.
 */

import { MANIFEST_FILE, readManifestVersion, serializeManifest, WORKSPACE_MANIFEST, type WorkspaceManifest } from './manifest.js';

export type UpgradeStep =
  /** Move files in `dir` (non-recursive) whose NAME matches `pattern` (a RegExp source) into `to`. */
  | { op: 'moveMatching'; dir: string; pattern: string; to: string }
  | { op: 'move'; from: string; to: string }
  | { op: 'remove'; path: string };

export interface ManifestMigration {
  readonly from: number;
  readonly to: number;
  readonly steps: readonly UpgradeStep[];
}

export const MANIFEST_MIGRATIONS: readonly ManifestMigration[] = [
  {
    // v1 kept dated session notes loose in memory/; v2 splits short-term (memory/session, machine-local) from long-term.
    from: 1,
    to: 2,
    steps: [
      { op: 'moveMatching', dir: 'memory', pattern: '^\\d{4}-\\d{2}-\\d{2}\\.md$', to: 'memory/session' },
      { op: 'move', from: 'memory/team-memory.json', to: 'memory/session/team-memory.json' },
      { op: 'remove', path: 'memory/.gitkeep' },
    ],
  },
];

export interface UpgradePlan {
  from: number;
  to: number;
  steps: UpgradeStep[];
  /** The folder was written by a newer release than `target`: nothing is planned and nothing may be touched. */
  newer: boolean;
}

export function planUpgrade(fromVersion: number, target: WorkspaceManifest = WORKSPACE_MANIFEST): UpgradePlan {
  const to = target.version;
  if (fromVersion > to) return { from: fromVersion, to, steps: [], newer: true };
  const steps: UpgradeStep[] = [];
  for (let v = fromVersion; v < to; ) {
    const migration = MANIFEST_MIGRATIONS.find((m) => m.from === v);
    if (!migration) throw new Error(`No workspace migration from layout v${v} (target v${to})`);
    steps.push(...migration.steps);
    v = migration.to;
  }
  return { from: fromVersion, to, steps, newer: false };
}

/** All paths relative to the `.builderforce/` folder, POSIX. */
export interface WorkspaceFs {
  /** `null` when missing. */
  readText(rel: string): Promise<string | null>;
  /** Creates parent directories. */
  writeText(rel: string, text: string): Promise<void>;
  /** File names in a directory; `[]` when missing. */
  list(relDir: string): Promise<string[]>;
  /** Creates parent directories. Callers handle an existing target before calling. */
  move(from: string, to: string): Promise<void>;
  /** No-op when missing. */
  remove(rel: string): Promise<void>;
}

export interface UpgradeResult extends UpgradePlan {
  /** The steps that changed something (a step with nothing to do is not listed). */
  applied: UpgradeStep[];
}

/** Move one file to `to`; returns whether anything changed. Never overwrites. */
async function moveFile(fs: WorkspaceFs, from: string, to: string): Promise<boolean> {
  const text = await fs.readText(from);
  if (text === null) return false;
  const existing = await fs.readText(to);
  if (existing === null) {
    await fs.move(from, to);
    return true;
  }
  // Only append-only markdown can be merged; anything else keeps the target and leaves the source alone.
  if (!from.endsWith('.md')) return false;
  await fs.writeText(to, `${existing}${existing === '' || existing.endsWith('\n') ? '' : '\n'}${text}`);
  await fs.remove(from);
  return true;
}

async function applyStep(fs: WorkspaceFs, step: UpgradeStep): Promise<boolean> {
  if (step.op === 'move') return moveFile(fs, step.from, step.to);
  if (step.op === 'remove') {
    if ((await fs.readText(step.path)) === null) return false;
    await fs.remove(step.path);
    return true;
  }
  const re = new RegExp(step.pattern);
  let changed = false;
  for (const name of (await fs.list(step.dir)).filter((n) => re.test(n)).sort()) {
    if (await moveFile(fs, `${step.dir}/${name}`, `${step.to}/${name}`)) changed = true;
  }
  return changed;
}

/** Upgrade the folder to `target`. Errors propagate (the caller reports them); the manifest is stamped only on success. */
export async function upgradeWorkspace(fs: WorkspaceFs, target: WorkspaceManifest = WORKSPACE_MANIFEST): Promise<UpgradeResult> {
  const raw = await fs.readText(MANIFEST_FILE);
  const plan = planUpgrade(readManifestVersion(raw), target);
  if (plan.newer) return { ...plan, applied: [] };
  const applied: UpgradeStep[] = [];
  for (const step of plan.steps) {
    if (await applyStep(fs, step)) applied.push(step);
  }
  const stamped = serializeManifest(target);
  if (raw !== stamped) await fs.writeText(MANIFEST_FILE, stamped);
  return { ...plan, applied };
}
