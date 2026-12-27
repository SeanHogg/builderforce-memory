/**
 * Long-term memory files — one COMMITTED markdown file per code area under `memory/long-term/`.
 *
 * Short-term memory (per run/session notes, `memory/session/`) is machine-local. Long-term memory is what
 * survives: created when a run's transcript is compacted or a person triggers Consolidate, shared through
 * git. Each file holds the area's code map (the `consolidate` / `mergeConsolidated` format) and the facts
 * learned there. Rendering is deterministic so git diffs stay clean.
 *
 * Pure: no `node:*`, no I/O — files arrive through a {@link WorkspaceFs}.
 */

import { CONSOLIDATED_KEY_PREFIX, CONSOLIDATED_ROOT_AREA } from '../working/codemapAreas.js';
import { consolidatedKey, mergeConsolidated } from '../working/consolidate.js';
import type { ConsolidatedMemory } from '../working/types.js';
import { MEMORY_LONG_TERM_DIR } from './manifest.js';
import type { WorkspaceFs } from './upgrade.js';

export interface LongTermFact { text: string; at: string }
export interface LongTermArea {
  /** The `consolidatedKey` (`codemap:<area>`). */
  key: string;
  /** The key without {@link CONSOLIDATED_KEY_PREFIX}. */
  area: string;
  /** The consolidated content (`mergeConsolidated` format). */
  map: string;
  /** Newest first. */
  facts: LongTermFact[];
  updatedAt: string;
}

/** Facts kept per area; the oldest are dropped past it. */
export const MAX_LONG_TERM_FACTS = 50;
const ROOT_FILE = '_root.md';
const MAX_SLUG = 100;
const MAP_HEADING = '## Where the code is';
const FACTS_HEADING = '## Learned';

function hash(s: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193);
  return (h >>> 0).toString(16).padStart(8, '0');
}

/** Deterministic, filesystem-safe: `clients/vscode/src` → `clients--vscode--src.md`. A lossy slug carries a hash so two areas never share a file. */
export function longTermFileName(area: string): string {
  if (area === CONSOLIDATED_ROOT_AREA) return ROOT_FILE;
  const base = area.split('/').filter(Boolean).join('--');
  const safe = base.replace(/[^A-Za-z0-9._-]/g, '-').replace(/^\.+/, '_');
  const lossy = safe !== base || safe.length > MAX_SLUG || safe === '';
  return `${lossy ? `${safe.slice(0, MAX_SLUG)}-${hash(area)}` : safe}.md`;
}

const oneLine = (s: string): string => s.replace(/\s+/g, ' ').trim();
const areaOfKey = (key: string): string => (key.startsWith(CONSOLIDATED_KEY_PREFIX) ? key.slice(CONSOLIDATED_KEY_PREFIX.length) : key);

export function renderLongTermArea(a: LongTermArea): string {
  const facts = a.facts.map((f) => `- ${oneLine(f.text)}${f.at ? ` _(${f.at})_` : ''}`);
  return [
    '---',
    `key: ${a.key}`,
    `area: ${a.area}`,
    `updatedAt: ${a.updatedAt}`,
    '---',
    '',
    MAP_HEADING,
    '',
    a.map.trim(),
    '',
    FACTS_HEADING,
    '',
    ...facts,
    '',
  ].join('\n');
}

const FRONT_MATTER = /^---\n([\s\S]*?)\n---\n/;
const FACT = /^[-*] (.+?)(?: _\(([^()]*)\)_)?$/;

/** The inverse of {@link renderLongTermArea}; tolerant of hand edits to the facts list. `null` when the text is not a long-term file. */
export function parseLongTermArea(text: string): LongTermArea | null {
  const src = text.replace(/\r\n/g, '\n');
  const fm = FRONT_MATTER.exec(src);
  if (!fm) return null;
  const meta = new Map<string, string>();
  for (const line of fm[1]!.split('\n')) {
    const i = line.indexOf(': ');
    if (i > 0) meta.set(line.slice(0, i).trim(), line.slice(i + 2).trim());
  }
  const key = meta.get('key');
  if (!key) return null;
  const body = src.slice(fm[0].length);
  const mapAt = body.indexOf(MAP_HEADING);
  if (mapAt < 0) return null;
  const factsAt = body.lastIndexOf(`\n${FACTS_HEADING}`);
  const mapEnd = factsAt >= mapAt ? factsAt : body.length;
  const map = body.slice(mapAt + MAP_HEADING.length, mapEnd).trim();
  const facts: LongTermFact[] = [];
  if (factsAt >= mapAt) {
    for (const line of body.slice(factsAt + 1 + FACTS_HEADING.length).split('\n')) {
      const m = FACT.exec(line.trim());
      if (m && m[1]!.trim()) facts.push({ text: m[1]!.trim(), at: m[2] ?? '' });
    }
  }
  return { key, area: meta.get('area') || areaOfKey(key), map, facts, updatedAt: meta.get('updatedAt') ?? '' };
}

export interface PromotionInput {
  maps: readonly ConsolidatedMemory[];
  facts?: readonly { area?: string; text: string }[];
  at: string;
}

/**
 * Fold a run's maps and facts into the long-term areas. Returns ONLY the areas that changed (new or updated).
 * Maps merge through `mergeConsolidated`; a fact already present (trimmed, case-insensitive) is not repeated;
 * facts with no area go to the root area; each area keeps at most {@link MAX_LONG_TERM_FACTS}, newest first.
 */
export function promoteToLongTerm(existing: readonly LongTermArea[], input: PromotionInput): LongTermArea[] {
  const areas = new Map(existing.map((a) => [a.key, a] as const));
  const touched = new Set<string>();
  const current = (key: string): LongTermArea =>
    areas.get(key) ?? { key, area: areaOfKey(key), map: '', facts: [], updatedAt: '' };

  for (const m of input.maps) {
    const prior = current(m.key);
    const map = mergeConsolidated(m.key, prior.map, m.content);
    if (areas.has(m.key) && map === prior.map) continue;
    areas.set(m.key, { ...prior, map, updatedAt: input.at });
    touched.add(m.key);
  }

  const fresh = new Map<string, LongTermFact[]>();
  const seen = new Map<string, Set<string>>();
  for (const f of input.facts ?? []) {
    const text = oneLine(f.text);
    if (!text) continue;
    const key = consolidatedKey(f.area?.trim() || CONSOLIDATED_ROOT_AREA);
    let have = seen.get(key);
    if (!have) {
      have = new Set(current(key).facts.map((x) => oneLine(x.text).toLowerCase()));
      seen.set(key, have);
    }
    const normalized = text.toLowerCase();
    if (have.has(normalized)) continue;
    have.add(normalized);
    let added = fresh.get(key);
    if (!added) fresh.set(key, added = []);
    added.push({ text, at: input.at });
  }
  for (const [key, added] of fresh) {
    const prior = current(key);
    areas.set(key, { ...prior, facts: [...added.slice(-MAX_LONG_TERM_FACTS).reverse(), ...prior.facts].slice(0, MAX_LONG_TERM_FACTS), updatedAt: input.at });
    touched.add(key);
  }
  return [...touched].sort().map((k) => areas.get(k)!);
}

// Settle each batch before propagating a failure so a retry never overlaps
// writes from the previous attempt. Consume results in source order.
async function eachFile<T>(paths: readonly string[], load: (path: string) => Promise<T>, consume?: (value: T) => void) {
  const batchSize = 8;
  for (let i = 0; i < paths.length; i += batchSize) {
    const results = await Promise.allSettled(paths.slice(i, i + batchSize).map(load));
    for (const result of results) {
      if (result.status === 'rejected') throw result.reason;
      consume?.(result.value);
    }
  }
}

/** Every long-term area on disk, sorted by key. Files that are not long-term files are ignored. */
export async function readLongTermAreas(fs: WorkspaceFs): Promise<LongTermArea[]> {
  const out: LongTermArea[] = [];
  const names = (await fs.list(MEMORY_LONG_TERM_DIR)).filter((n) => n.endsWith('.md')).sort();
  await eachFile(names, name => fs.readText(`${MEMORY_LONG_TERM_DIR}/${name}`), text => {
    const area = text === null ? null : parseLongTermArea(text);
    if (area) out.push(area);
  });
  return out.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
}

/** Write each area to its file — only when the rendered text differs, so an unchanged area costs no write and no git diff. */
export async function writeLongTermAreas(fs: WorkspaceFs, areas: readonly LongTermArea[]): Promise<void> {
  // Only the final value for each normalized path survives. Keep at most
  // eight rendered documents and their previous contents in flight.
  const targets = new Map<string, LongTermArea>();
  for (const area of areas) targets.set(`${MEMORY_LONG_TERM_DIR}/${longTermFileName(area.area)}`, area);
  await eachFile([...targets.keys()], async rel => {
    const text = renderLongTermArea(targets.get(rel)!);
    if ((await fs.readText(rel)) !== text) await fs.writeText(rel, text);
  });
}
