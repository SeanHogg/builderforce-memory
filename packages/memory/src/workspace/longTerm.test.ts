/**
 * src/workspace/longTerm.test.ts — long-term memory files: render/parse, slugs, promotion.
 */

import { memFs } from './memFs.test-util.js';
import {
  longTermFileName,
  MAX_LONG_TERM_FACTS,
  parseLongTermArea,
  promoteToLongTerm,
  readLongTermAreas,
  renderLongTermArea,
  writeLongTermAreas,
  type LongTermArea,
} from './longTerm.js';

const MAP = [
  'Code map for `clients/vscode/src` (mapped 2026-12-01).',
  'Open these first instead of searching:',
  '- clients/vscode/src/a.ts (changed)',
  '- clients/vscode/src/b.ts (read 2×)',
].join('\n');

const area = (over: Partial<LongTermArea> = {}): LongTermArea => ({
  key: 'codemap:clients/vscode/src',
  area: 'clients/vscode/src',
  map: MAP,
  facts: [{ text: 'Newest fact', at: '2026-12-02' }, { text: 'Older fact', at: '2026-12-01' }],
  updatedAt: '2026-12-02',
  ...over,
});

describe('longTermFileName', () => {
  it('slugs deterministically', () => {
    expect(longTermFileName('clients/vscode/src')).toBe('clients--vscode--src.md');
    expect(longTermFileName('clients/vscode/src')).toBe(longTermFileName('clients/vscode/src'));
  });

  it('gives the root area a fixed name', () => {
    expect(longTermFileName('(root)')).toBe('_root.md');
  });

  it('keeps unsafe characters out and disambiguates lossy slugs with a hash', () => {
    const a = longTermFileName('a b/c');
    const b = longTermFileName('a-b/c');
    expect(a).toMatch(/^[A-Za-z0-9._-]+\.md$/);
    expect(a).not.toBe(b);
    expect(longTermFileName('.github/workflows')).toMatch(/^_/);
  });
});

describe('render / parse', () => {
  it('round-trips', () => {
    expect(parseLongTermArea(renderLongTermArea(area()))).toEqual(area());
  });

  it('round-trips an area with no facts and one with an empty map', () => {
    expect(parseLongTermArea(renderLongTermArea(area({ facts: [] })))).toEqual(area({ facts: [] }));
    expect(parseLongTermArea(renderLongTermArea(area({ map: '' })))).toEqual(area({ map: '' }));
  });

  it('renders deterministically with facts newest first', () => {
    const text = renderLongTermArea(area());
    expect(renderLongTermArea(area())).toBe(text);
    expect(text).toContain('## Where the code is');
    expect(text).toContain('## Learned');
    expect(text).toContain('- Newest fact _(2026-12-02)_\n- Older fact _(2026-12-01)_');
  });

  it('tolerates hand edits to the facts list (no date, star bullets, blank lines, CRLF)', () => {
    const text = renderLongTermArea(area()).replace('- Older fact _(2026-12-01)_', '\n* Hand written fact\n- Plain fact').replace(/\n/g, '\r\n');
    const parsed = parseLongTermArea(text)!;
    expect(parsed.facts).toEqual([
      { text: 'Newest fact', at: '2026-12-02' },
      { text: 'Hand written fact', at: '' },
      { text: 'Plain fact', at: '' },
    ]);
    expect(parsed.map).toBe(MAP);
  });

  it('returns null for text that is not a long-term file', () => {
    expect(parseLongTermArea('# Just notes')).toBeNull();
    expect(parseLongTermArea('---\narea: x\n---\n\n## Where the code is\n')).toBeNull();
    expect(parseLongTermArea('---\nkey: codemap:x\n---\nno headings')).toBeNull();
  });
});

describe('promoteToLongTerm', () => {
  const at = '2026-12-03';
  const next = (lines: string[]) => ({ key: 'codemap:clients/vscode/src', content: ['Code map for `clients/vscode/src` (mapped 2026-12-03).', 'Open these first instead of searching:', ...lines].join('\n') });

  it('creates an area from a map', () => {
    const out = promoteToLongTerm([], { maps: [next(['- clients/vscode/src/a.ts (changed)'])], at });
    expect(out).toHaveLength(1);
    expect(out[0]).toMatchObject({ key: 'codemap:clients/vscode/src', area: 'clients/vscode/src', updatedAt: at, facts: [] });
    expect(out[0]!.map).toContain('- clients/vscode/src/a.ts (changed)');
  });

  it('merges maps through mergeConsolidated: a later small run adds, a (deleted) entry removes', () => {
    const [first] = promoteToLongTerm([], { maps: [next(['- x/a.ts (changed)', '- x/b.ts'])], at });
    const [second] = promoteToLongTerm([first!], { maps: [next(['- x/c.ts (changed)'])], at: '2026-12-04' });
    expect(second!.map).toContain('- x/c.ts (changed)');
    expect(second!.map).toContain('- x/a.ts (changed earlier)');
    expect(second!.map).toContain('- x/b.ts');
    const [third] = promoteToLongTerm([second!], { maps: [next(['- x/b.ts (deleted)'])], at: '2026-12-05' });
    expect(third!.map).not.toContain('x/b.ts');
    expect(third!.map).toContain('x/a.ts');
  });

  it('returns only the areas that changed', () => {
    const untouched = area({ key: 'codemap:other/place', area: 'other/place' });
    const out = promoteToLongTerm([untouched], { maps: [next(['- x/a.ts'])], at });
    expect(out.map((a) => a.key)).toEqual(['codemap:clients/vscode/src']);
    expect(promoteToLongTerm([untouched], { maps: [], at })).toEqual([]);
  });

  it('does not report an area whose merged map is unchanged', () => {
    const [first] = promoteToLongTerm([], { maps: [next(['- x/a.ts'])], at });
    expect(promoteToLongTerm([first!], { maps: [next(['- x/a.ts'])], at })).toEqual([]);
  });

  it('files facts without an area under the root area', () => {
    const [root] = promoteToLongTerm([], { maps: [], facts: [{ text: 'Use pnpm' }], at });
    expect(root).toMatchObject({ key: 'codemap:(root)', area: '(root)', updatedAt: at, facts: [{ text: 'Use pnpm', at }] });
  });

  it('dedupes facts (trimmed, case-insensitive) against existing and within the input', () => {
    const existing = area();
    const out = promoteToLongTerm([existing], {
      maps: [],
      facts: [
        { area: 'clients/vscode/src', text: '  newest FACT ' },
        { area: 'clients/vscode/src', text: 'Brand new' },
        { area: 'clients/vscode/src', text: 'brand NEW' },
      ],
      at,
    });
    expect(out).toHaveLength(1);
    expect(out[0]!.facts.map((f) => f.text)).toEqual(['Brand new', 'Newest fact', 'Older fact']);
    expect(promoteToLongTerm([existing], { maps: [], facts: [{ area: 'clients/vscode/src', text: 'older fact' }], at })).toEqual([]);
  });

  it('caps facts per area, dropping the oldest', () => {
    const many = Array.from({ length: MAX_LONG_TERM_FACTS }, (_, i) => ({ text: `old ${i}`, at: '2026-01-01' }));
    const [out] = promoteToLongTerm([area({ facts: many })], { maps: [], facts: [{ area: 'clients/vscode/src', text: 'fresh' }], at });
    expect(out!.facts).toHaveLength(MAX_LONG_TERM_FACTS);
    expect(out!.facts[0]!.text).toBe('fresh');
    expect(out!.facts.some((f) => f.text === `old ${MAX_LONG_TERM_FACTS - 1}`)).toBe(false);
  });
});

describe('readLongTermAreas / writeLongTermAreas', () => {
  it('coalesces repeated paths and bounds outstanding writes', async () => {
    const fs = memFs();
    const write = fs.writeText;
    let active = 0, peak = 0;
    fs.writeText = async (path, text) => {
      peak = Math.max(peak, ++active);
      await write(path, text);
      active--;
    };
    const rows = Array.from({ length: 20 }, (_, i) => area({ area: 'a' + i }));
    const last = area({ area: 'a0', map: 'last' });
    await writeLongTermAreas(fs, [...rows, last]);
    expect(peak).toBeGreaterThan(1);
    expect(peak).toBeLessThanOrEqual(8);
    expect(fs.writes).toHaveLength(20);
    expect(fs.files.get('memory/long-term/a0.md')).toBe(renderLongTermArea(last));
  });

  it('bounds parallel reads and keeps filename order for equal keys', async () => {
    const fs = memFs();
    const titles = Array.from({ length: 19 }, (_, i) => String(i).padStart(2, '0'));
    for (const title of [...titles].reverse()) {
      fs.files.set(`memory/long-term/${title}.md`, renderLongTermArea(area({ map: title })));
    }
    const read = fs.readText;
    let active = 0, peak = 0;
    fs.readText = async (path) => {
      peak = Math.max(peak, ++active);
      const text = await read(path);
      active--;
      return text;
    };
    expect((await readLongTermAreas(fs)).map(a => a.map)).toEqual(titles);
    expect(peak).toBeGreaterThan(1);
    expect(peak).toBeLessThanOrEqual(8);
  });

  it('writes one file per area, reads them back sorted, and skips non-long-term files', async () => {
    const fs = memFs({ 'memory/long-term/README.md': '# hello' });
    const b = area({ key: 'codemap:b', area: 'b' });
    const a = area({ key: 'codemap:a', area: 'a' });
    await writeLongTermAreas(fs, [b, a]);
    expect(fs.files.has('memory/long-term/a.md')).toBe(true);
    expect(await readLongTermAreas(fs)).toEqual([a, b]);
  });

  it('writes only when the rendered text differs', async () => {
    const fs = memFs();
    await writeLongTermAreas(fs, [area()]);
    fs.writes.length = 0;
    await writeLongTermAreas(fs, [area()]);
    expect(fs.writes).toEqual([]);
    await writeLongTermAreas(fs, [area({ facts: [] })]);
    expect(fs.writes).toEqual(['memory/long-term/clients--vscode--src.md']);
  });
});
