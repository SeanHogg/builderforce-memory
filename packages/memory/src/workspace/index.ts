/**
 * Workspace — the `@seanhogg/builderforce-memory/workspace` subpath.
 *
 * The versioned layout of a repo's `.builderforce/` folder:
 *
 *   - the MANIFEST ({@link WORKSPACE_MANIFEST}): which layout version the folder follows and which entries
 *     are committed (shared via git) or machine-local (git-ignored);
 *   - the UPGRADE ({@link upgradeWorkspace}): migrates an older folder to the published manifest, never
 *     touching a folder written by a newer release;
 *   - the memory split: SHORT-TERM per-session notes (`memory/session/`, machine-local) and LONG-TERM
 *     committed artifacts, one file per code area (`memory/long-term/`, {@link promoteToLongTerm}).
 *
 * Pure: no `node:*`, no I/O — the folder is reached through an injected {@link WorkspaceFs}.
 */

export {
  entryKind,
  machineLocalEntries,
  MANIFEST_FILE,
  MEMORY_LONG_TERM_DIR,
  MEMORY_SESSION_DIR,
  readManifestVersion,
  serializeManifest,
  WORKSPACE_MANIFEST,
} from './manifest.js';
export type { EntryKind, WorkspaceManifest } from './manifest.js';

export { MANIFEST_MIGRATIONS, planUpgrade, upgradeWorkspace } from './upgrade.js';
export type { ManifestMigration, UpgradePlan, UpgradeResult, UpgradeStep, WorkspaceFs } from './upgrade.js';

export {
  longTermFileName,
  MAX_LONG_TERM_FACTS,
  parseLongTermArea,
  promoteToLongTerm,
  readLongTermAreas,
  renderLongTermArea,
  writeLongTermAreas,
} from './longTerm.js';
export type { LongTermArea, LongTermFact, PromotionInput } from './longTerm.js';
