/**
 * src/knowledge/cards.test.ts
 * `toCardsCooperative` is `toCards` driven cooperatively: the same cards, a pause per due budget, `null` on abort.
 */

import { toCards, toCardsCooperative } from './cards.js';
import type { CooperativeBudget } from './cooperative.js';
import type { KEdge, KNode, KnowledgeGraph } from './model.js';
import { compareStr } from './refs.js';
import { edge, fileNode, ref, ROOT } from './testkit.test-util.js';

const graphOf = (nodes: KNode[], edges: KEdge[]): KnowledgeGraph => ({
    scope: { rootId: ROOT, packs: ['docs'], digest: 'd' },
    nodes, edges, findings: [],
    stats: { sources: 0, nodes: nodes.length, edges: edges.length, stale: 0, truncated: false },
});

const node = (r: string, kind: string, label: string, extra: Partial<KNode> = {}): KNode =>
    ({ ref: r, kind, label, pack: 'docs', importance: 0, origin: 'extracted', ...extra });

const raw = (from: string, to: string, kind: string, weight = 1): KEdge => ({ from, to, kind, weight, origin: 'extracted' });

/** Files with areas, symbols, sections, entities, claims, a self-loop, duplicate edges and edges to absent nodes. */
function mixedGraph(): KnowledgeGraph {
    const area = ref('src');
    const a = fileNode('src/a.ts', { area, partition: 'src', importance: 0.5, badges: { doc: 'The a module' } });
    const b = fileNode('src/b.ts', { area, partition: 'src', importance: 0.3 });
    const md = fileNode('docs/guide.md', { partition: 'docs', badges: { 'fm.tags': 'Alpha, beta' } });
    const nodes: KNode[] = [
        md, b, a,
        node(area, 'area', 'src', { partition: 'src' }),
        node(`${ref('src/a.ts')}#foo`, 'symbol', 'foo'),
        node(`${ref('docs/guide.md')}#guide`, 'section', 'Guide', { badges: { breadcrumb: 'Guide', excerpt: 'x'.repeat(600) } }),
        node('ent:docs:lease', 'entity', 'Lease (contract)', { badges: { type: 'contract', aliases: 'tenancy,Rental' } }),
        node('claim:1', 'claim', 'Lease ends 2027'),
        node(ref('docs/nope.md'), 'missing', 'nope.md'),
    ];
    const edges: KEdge[] = [
        edge('src/a.ts', 'src/b.ts', 'references'),
        edge('src/a.ts', 'src/b.ts', 'references'), // duplicate
        edge('src/a.ts', 'src/a.ts', 'references'), // self-loop
        raw(ref('src/a.ts'), `${ref('src/a.ts')}#foo`, 'contains'),
        raw(ref('docs/guide.md'), `${ref('docs/guide.md')}#guide`, 'contains'),
        raw(`${ref('docs/guide.md')}#guide`, ref('docs/nope.md'), 'links'),
        raw(`${ref('docs/guide.md')}#guide`, 'ent:docs:lease', 'mentions'),
        raw('claim:1', 'ent:docs:lease', 'mentions'),
        raw('claim:1', `${ref('docs/guide.md')}#guide`, 'about'),
        raw(ref('src/b.ts'), ref('src/absent.ts'), 'references'), // to an absent node
        raw(ref('src/gone.ts'), ref('src/a.ts'), 'references', 3), // from an absent node
    ];
    return graphOf(nodes, edges);
}

/** A budget that is always due and counts its pauses; `onPause` runs inside each pause. */
function alwaysDue(onPause: (n: number) => void = () => {}): CooperativeBudget & { pauses: number } {
    const b = {
        pauses: 0,
        due: () => true,
        pause: async () => { b.pauses += 1; onPause(b.pauses); },
    };
    return b;
}

describe('toCardsCooperative', () => {
    it('regression: equals toCards on a mixed graph', async () => {
        const g = mixedGraph();
        expect(await toCardsCooperative(g)).toEqual(toCards(g));
    });

    it('regression: equals toCards on an empty graph', async () => {
        const g = graphOf([], []);
        expect(await toCardsCooperative(g)).toEqual(toCards(g));
        expect(toCards(g)).toEqual([]);
    });

    it('regression: pauses once per card when the budget is always due, and still equals toCards', async () => {
        const g = mixedGraph();
        const budget = alwaysDue();
        const cards = await toCardsCooperative(g, budget);
        expect(budget.pauses).toBe(g.nodes.length);
        expect(cards).toEqual(toCards(g));
    });

    it('regression: aborting inside a pause returns null', async () => {
        const ctrl = new AbortController();
        const budget = alwaysDue((n) => { if (n === 2) ctrl.abort(); });
        expect(await toCardsCooperative(mixedGraph(), budget, ctrl.signal)).toBeNull();
        expect(budget.pauses).toBe(2);
    });

    it('regression: an already-aborted signal returns null without building a card', async () => {
        const ctrl = new AbortController();
        ctrl.abort();
        const budget = alwaysDue();
        expect(await toCardsCooperative(mixedGraph(), budget, ctrl.signal)).toBeNull();
        expect(budget.pauses).toBe(0);
    });

    it('regression: toCards stays sorted by id with one card per node', () => {
        const g = mixedGraph();
        const ids = toCards(g).map((c) => c.id);
        expect(ids).toEqual(g.nodes.map((n) => n.ref).sort(compareStr));
    });
});
