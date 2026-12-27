/**
 * knowledge/build.ts — `buildGraph`: join perception (extracted, computed) with memory
 * (stored facts and relations) into one bounded {@link KnowledgeGraph} (PRD 38 §4.1).
 *
 *   1. extracted nodes/edges (analyzer output merges its badges into the same refs);
 *   2. facts become nodes, joined to sources by `fileAnchors.path`; a model fact whose
 *      anchor hash differs from the source's current hash is `stale`;
 *   3. stored relations become edges; near-duplicate pairs become `near-duplicate` edges
 *      (an exact `duplicate` between the same pair wins); live changes badge nodes and
 *      `runFiles` become `co-changed` edges;
 *   4. partitions, areas, verdicts; PageRank importance; communities (`communityId` /
 *      `communityConfidence` badges, Q in the stats); hidden co-change (`coChangeHidden` on files
 *      whose caller-stamped `coChange` badge names partners no reference edge explains, PRD 38 P4);
 *      findings; then truncation.
 *
 * Deterministic: equal input ⇒ byte-identical JSON. Every list is sorted, every sort ends
 * on ref, objects are built with a fixed key order.
 */

import { areaOfPath } from '../working/codemapAreas.js';
import { Sha256 } from '../retrieval/knowledge-index/sha256.js';
import type {
    BuildGraphInput, BuildGraphOptions, Extracted, GraphSystem, KEdge, KNode, KnowledgeGraph, NodeRef,
    PartitionRegistry, StoredFact,
} from './model.js';
import { crossesSystems, placeInSystem } from './systems.js';
import { computeFindings, computeFindingsWith } from './findings.js';
import { pageRank } from './importance.js';
import { applyCommunities } from './communities.js';
import { applyCoChangeHidden } from './coChange.js';
import { loadPartitions, partitionOf, verdictOf } from './partitions.js';
import { entityName } from './resolve.js';
import { isSymbolEdgeKind } from './symbolEdges.js';
import {
    basenameOf, compareStr, factRef, FALLBACK_PACK_ID, fileRefOf, nameResolver, pathOfRef, round6, sortBy, srcRef, writeCanonicalJson,
} from './refs.js';
import { buildOutline } from './outline.js';
import { truncateGraph } from './truncate.js';
import { LINKABLE_DOC_EXT } from './sources.js';

export const DEFAULT_MAX_NODES = 400;
export const MAX_NODES_CAP = 2000;
const LABEL_CHARS = 120;
const DIGEST_CHUNK_CHARS = 1 << 16;

const edgeId = (from: string, to: string, kind: string) => `${from}\u0000${to}\u0000${kind}`;
export const compareEdges = (a: KEdge, b: KEdge): number =>
    compareStr(a.from, b.from) || compareStr(a.to, b.to) || compareStr(a.kind, b.kind)
    || compareStr(a.byName ?? '', b.byName ?? '');

/**
 * sha-256 over the canonical input: equal inputs (in any order) ⇒ equal digests. Streamed into the hash a piece at a time
 * (`writeCanonicalJson`), so a whole repository's input is never held as one string; the bytes are `canonicalJson`'s.
 */
export function graphDigest(input: BuildGraphInput): string {
    const hash = new Sha256();
    // Pieces are single tokens: hashing each alone would encode millions of tiny strings, so they go in ~64K at a time.
    let pending = '';
    writeCanonicalJson({
        rootId: input.rootId,
        packs: input.packs.map((p) => p.id).sort(compareStr),
        extracted: lazyMap(sortBy(input.extracted, (e) => e.sourceRef, (e) => e.sourceHash), canonicalExtracted),
        facts: lazyMap(sortBy(input.facts, (f) => f.key), (f) => ({ ...f, fileAnchors: sortBy(f.fileAnchors, (a) => a.path) })),
        relations: sortBy(input.relations, (r) => r.from, (r) => r.to, (r) => r.kind),
        live: input.live && {
            changes: sortBy(input.live.changes, (c) => c.path),
            runFiles: nonEmpty(input.live.runFiles) && [...input.live.runFiles!].sort(compareStr),
        },
        nearDuplicates: nonEmpty(input.nearDuplicates) && sortBy(input.nearDuplicates!, (p) => p.a, (p) => p.b),
        systems: nonEmpty(input.systems) && sortBy(input.systems!, (s) => s.path),
    }, (chunk) => {
        pending += chunk;
        if (pending.length >= DIGEST_CHUNK_CHARS) { hash.update(pending); pending = ''; }
    });
    return hash.update(pending).hex();
}

/** `items.map(f)`, one item at a time: the digest holds one canonical copy, not a copy of the whole list. */
function* lazyMap<T, U>(items: readonly T[], f: (t: T) => U): Generator<U> {
    for (const item of items) yield f(item);
}

/** The systems with the file nodes each holds (the graph's own count, before any cut). */
function systemsMeta(systems: readonly GraphSystem[], nodes: readonly KNode[]): GraphSystem[] {
    const files = new Map<string, number>();
    const assets = new Map<string, number>();
    for (const n of nodes) {
        if (n.kind !== 'file' || n.system === undefined) continue;
        const into = n.badges?.['asset'] !== undefined ? assets : files;
        into.set(n.system, (into.get(n.system) ?? 0) + 1);
    }
    return systems.map((s) => ({ ...s, files: files.get(s.path) ?? 0, ...(assets.has(s.path) ? { assets: assets.get(s.path)! } : {}) }));
}

/** An absent list and an empty list mean the same input, so they hash the same. */
const nonEmpty = (xs: readonly unknown[] | undefined): boolean | undefined => (xs && xs.length > 0) || undefined;

function canonicalExtracted(e: Extracted) {
    return {
        sourceRef: e.sourceRef, sourceHash: e.sourceHash,
        nodes: sortBy(e.nodes, (n) => n.ref),
        edges: [...e.edges].sort(compareEdges),
        keys: sortBy(e.keys, (k) => k.ref, (k) => k.key),
    };
}

function mergeBadges(a?: Record<string, number | string>, b?: Record<string, number | string>) {
    if (!a) return b && { ...b };
    if (!b) return { ...a };
    const out = { ...a };
    // Commutative: on a conflict the larger value (as a string) wins, whatever the order.
    for (const [k, v] of Object.entries(b)) out[k] = k in out && String(out[k]) >= String(v) ? out[k]! : v;
    return out;
}

/** A node label: one line, at most 120 characters. */
export function oneLineLabel(text: string): string {
    const flat = text.replace(/\s+/g, ' ').trim();
    return flat.length > LABEL_CHARS ? `${flat.slice(0, LABEL_CHARS - 1)}…` : flat;
}

class GraphBuilder {
    readonly nodes = new Map<NodeRef, KNode>();
    readonly edges = new Map<string, KEdge>();

    node(n: KNode): void {
        const prior = this.nodes.get(n.ref);
        if (!prior) { this.nodes.set(n.ref, { ...n, ...(n.badges ? { badges: { ...n.badges } } : {}) }); return; }
        const badges = mergeBadges(prior.badges, n.badges);
        if (badges) prior.badges = badges;
    }

    edge(e: KEdge): void {
        const id = edgeId(e.from, e.to, e.kind);
        const prior = this.edges.get(id);
        if (!prior) { this.edges.set(id, { ...e }); return; }
        prior.weight = Math.max(prior.weight, e.weight);
        if (e.cycle) prior.cycle = true;
        if (e.confidence !== undefined) prior.confidence = Math.max(prior.confidence ?? 0, e.confidence);
        if (e.stale && e.origin === 'model') prior.stale = true;
    }

    has(from: NodeRef, to: NodeRef, kind: string): boolean {
        return this.edges.has(edgeId(from, to, kind));
    }
}

/**
 * A model fact is stale when a source it was judged from changed (another hash) or is gone
 * (reviewed sources are present, the anchored one is not) — §5.2: never silently current.
 */
function factNode(f: StoredFact, rootId: string, g: GraphBuilder, sources: ReadonlySet<string>): KNode {
    const ref = factRef(f.key);
    const kind = f.key.startsWith('ent:') ? 'entity' : f.key.startsWith('claim:') ? 'claim' : 'fact';
    const anchors = sortBy(f.fileAnchors, (a) => a.path);
    const anchoredPack = anchors.map((a) => g.nodes.get(srcRef(rootId, a.path))?.pack).find(Boolean);
    const pack = kind === 'entity' ? f.key.split(':')[1] || FALLBACK_PACK_ID : anchoredPack ?? FALLBACK_PACK_ID;
    const stale = f.origin === 'model' && anchors.some((a) => {
        if (!a.contentHash) return false;
        const ref = srcRef(rootId, a.path);
        const current = g.nodes.get(ref)?.sourceHash;
        return current ? current !== a.contentHash : sources.size > 0 && !sources.has(ref);
    });
    const first = anchors[0];
    return {
        ref, kind, label: oneLineLabel(kind === 'entity' ? f.content || entityName(ref) : f.content), pack,
        importance: 0, origin: f.origin,
        ...(first?.contentHash ? { sourceHash: first.contentHash } : {}),
        ...(stale ? { stale: true } : {}),
        ...(first?.line !== undefined ? { badges: { line: first.line } } : {}),
    };
}

export function buildGraph(input: BuildGraphInput, opts: BuildGraphOptions = {}): KnowledgeGraph {
    const { rootId } = input;
    const g = new GraphBuilder();
    const sources = new Set<string>();

    const extracted = sortBy(input.extracted, (e) => e.sourceRef, (e) => e.sourceHash);
    for (const ex of extracted) {
        if (ex.sourceRef.startsWith('src:')) sources.add(ex.sourceRef);
        for (const n of sortBy(ex.nodes, (x) => x.ref)) g.node({ ...n, origin: 'extracted' });
    }
    // `[[Name]]` links are re-pointed here, over the files PRESENT now — never in the cached extract.
    const byName = nameResolver([...g.nodes.values()].filter((n) => n.kind === 'file').flatMap((n) => pathOfRef(n.ref) ?? []));
    for (const ex of extracted) {
        for (const e of [...ex.edges].sort(compareEdges)) {
            const edge = repointByName(e, rootId, byName);
            if (edge) g.edge({ ...edge, origin: 'extracted' });
        }
    }

    const facts = sortBy(input.facts, (f) => f.key);
    for (const f of facts) g.node(factNode(f, rootId, g, sources));
    for (const f of facts) {
        for (const a of sortBy(f.fileAnchors, (x) => x.path)) {
            const to = srcRef(rootId, a.path);
            if (g.nodes.has(to)) g.edge({ from: factRef(f.key), to, kind: 'about', weight: 1, origin: f.origin });
        }
    }

    for (const r of sortBy(input.relations, (x) => x.from, (x) => x.to, (x) => x.kind)) {
        g.edge({
            from: r.from, to: r.to, kind: r.kind, weight: r.weight, origin: r.origin,
            ...(r.confidence !== undefined ? { confidence: r.confidence } : {}),
            ...(r.origin === 'model' && r.staleAt ? { stale: true } : {}),
        });
    }

    for (const p of sortBy(input.nearDuplicates ?? [], (x) => x.a, (x) => x.b)) {
        if (p.a === p.b || p.a.startsWith('ent:') || p.b.startsWith('ent:')) continue;
        const [a, b] = (compareStr(p.a, p.b) < 0 ? [p.a, p.b] : [p.b, p.a]) as [NodeRef, NodeRef];
        if (!g.nodes.has(a) || !g.nodes.has(b) || g.has(a, b, 'duplicate') || g.has(b, a, 'duplicate')) continue;
        g.edge({ from: a, to: b, kind: 'near-duplicate', weight: round6(p.similarity), origin: 'extracted' });
    }

    const changed = applyLive(input, g);
    closeEndpoints(g);
    const registries = new Map(input.packs.map((p) => [p.id, loadPartitions(p)] as const));
    const systems = [...(input.systems ?? [])].sort((a, b) => compareStr(a.path, b.path));
    placeNodes(rootId, g, registries, systems);

    // The symbol-level kinds restate a dependency the file's `references` already carry (the code pack's rollup):
    // they draw the class/method bands and never re-weigh importance.
    const rank = pageRank([...g.nodes.keys()], [...g.edges.values()].filter((e) => !isSymbolEdgeKind(e.kind)));
    for (const n of g.nodes.values()) n.importance = rank.get(n.ref) ?? 0;
    const { modularity, method: communityMethod } = applyCommunities(g.nodes.values(), g.edges.values());
    applyCoChangeHidden(g.nodes.values(), g.edges.values());

    const allNodes = [...g.nodes.values()].map(finalNode).sort((a, b) => compareStr(a.ref, b.ref));
    const allEdges = [...g.edges.values()].map(finalEdge).sort(compareEdges);
    const packs = input.packs.map((p) => p.id).sort(compareStr);
    const full: KnowledgeGraph = {
        scope: { rootId, packs, digest: graphDigest(input) },
        nodes: allNodes, edges: allEdges, findings: [],
        ...(systems.length > 0 ? { meta: { systems: systemsMeta(systems, allNodes) } } : {}),
        stats: { sources: sources.size, nodes: allNodes.length, edges: allEdges.length, stale: 0, truncated: false, modularity, communityMethod },
    };
    // A findings provider (the host's fact index) sees the WHOLE graph, so its findings hold whether or not the view is cut.
    full.findings = opts.findings
        ? computeFindingsWith(full, input.packs, registries, input.nearDuplicates ?? [], opts.findings)
        : computeFindings(full, input.packs, registries, input.nearDuplicates ?? []);
    full.stats.stale = allNodes.filter((n) => n.stale).length;

    const maxNodes = Math.min(MAX_NODES_CAP, Math.max(1, Math.floor(opts.maxNodes ?? DEFAULT_MAX_NODES)));
    const cut = truncateGraph(full, { maxNodes, focus: opts.focus ?? [], changed });
    return {
        ...full,
        nodes: cut.nodes,
        edges: cut.edges,
        stats: { ...full.stats, nodes: cut.nodes.length, edges: cut.edges.length, truncated: cut.truncated },
        // An untruncated graph already holds everything; only a cut one needs the whole-graph outline.
        ...(cut.truncated ? { outline: buildOutline(full) } : {}),
    };
}

function applyLive(input: BuildGraphInput, g: GraphBuilder): NodeRef[] {
    const changed: NodeRef[] = [];
    if (!input.live) return changed;
    for (const c of sortBy(input.live.changes, (x) => x.path)) {
        const ref = srcRef(input.rootId, c.path);
        if (!g.nodes.has(ref)) continue;
        g.node({ ...g.nodes.get(ref)!, badges: { added: c.added, removed: c.removed, status: c.status } });
        changed.push(ref);
    }
    const run = [...new Set(input.live.runFiles ?? [])].sort(compareStr)
        .map((p) => srcRef(input.rootId, p)).filter((r) => g.nodes.has(r));
    for (let i = 0; i < run.length; i++) {
        for (let j = i + 1; j < run.length; j++) {
            g.edge({ from: run[i]!, to: run[j]!, kind: 'co-changed', weight: 1, origin: 'agent' });
        }
    }
    return changed;
}

/**
 * An extracted `byName` edge goes to the one present file of that name (ambiguous or none:
 * it keeps the beside-the-file target); `byName` itself is dropped. Null: it would link a file to itself.
 */
function repointByName(e: KEdge, rootId: string, resolve: (name: string) => string | undefined): KEdge | null {
    const { byName, ...edge } = e;
    const path = byName === undefined ? undefined : resolve(byName);
    if (path === undefined) return edge;
    const to = srcRef(rootId, path);
    return fileRefOf(e.from) === to ? null : { ...edge, to };
}

/**
 * A missing `src:` endpoint becomes a `missing` placeholder (a broken link); a missing fact drops the edge.
 * A `links` target with no file of its own name is resolved against the files present NOW — an extensionless
 * document target may name a sibling file like `troubleshooting.md`: an extract is cached, so it must record
 * the written target, but whether the file exists is decided here. (The docs pack's broken-link rule only
 * judges extensionless/document targets, so those are the only ones resolved.)
 */
function closeEndpoints(g: GraphBuilder): void {
    const byFolderExt = new Map<string, NodeRef>();
    for (const n of g.nodes.values()) {
        if (n.kind !== 'file') continue;
        const path = pathOfRef(n.ref);
        if (path === undefined || path.startsWith('../')) continue;
        const slash = path.lastIndexOf('/');
        const folder = slash === -1 ? '' : path.slice(0, slash + 1);
        const dot = path.lastIndexOf('.');
        if (dot === -1 || dot < slash + 1) continue;
        for (const ext of LINKABLE_DOC_EXT) {
            if (ext === path.slice(dot + 1).toLowerCase()) { byFolderExt.set(folder + path.slice(slash + 1, dot), n.ref); break; }
        }
    }
    for (const [id, e] of [...g.edges.entries()].sort((a, b) => compareStr(a[0], b[0]))) {
        const { from } = e;
        let { to } = e;
        // An extensionless `links` target may name an existing sibling document; otherwise a placeholder is fabricated below.
        if (e.kind === 'links' && !g.nodes.has(to)) {
            const path = pathOfRef(to);
            const resolved = path === undefined ? undefined : byFolderExt.get(path);
            if (resolved !== undefined) to = resolved;
        }
        const missingFrom = !g.nodes.has(from);
        const missingTo = !g.nodes.has(to);
        if (!missingFrom && !missingTo) {
            if (to !== e.to) g.edges.set(id, { ...e, to });
            continue;
        }
        if ((missingFrom && pathOfRef(from) === undefined) || (missingTo && pathOfRef(to) === undefined)) {
            g.edges.delete(id);
            continue;
        }
        for (const end of [from, to]) {
            if (g.nodes.has(end)) continue;
            const path = pathOfRef(end)!;
            const other = g.nodes.get(end === from ? to : from);
            g.node({
                ref: end, kind: 'missing', label: basenameOf(path) || path, pack: other?.pack ?? FALLBACK_PACK_ID,
                importance: 0, origin: 'extracted', badges: { missing: 1 },
            });
        }
        if (to !== e.to) g.edges.set(id, { ...e, to });
    }
}

function placeNodes(rootId: string, g: GraphBuilder, registries: Map<string, PartitionRegistry>, systems: readonly GraphSystem[]): void {
    // The system of EVERY node with a path (a `missing` node too): a file's link to a path in another system crosses systems.
    // Only file nodes are stamped with it (`KNode.system` is a file field); the rest are kept here.
    const systemOfRef = new Map<string, Pick<KNode, 'system'>>();
    for (const n of g.nodes.values()) {
        const path = pathOfRef(n.ref);
        if (path === undefined) continue;
        const reg = registries.get(n.pack);
        // A broken link out of the root (`../…`) has no folder in it to be a plane of.
        const partition = reg && !(n.kind === 'missing' && path.startsWith('../')) ? partitionOf(path, reg) : undefined;
        if (partition !== undefined) n.partition = partition;
        const area = areaOfPath(path);
        if (area) n.area = srcRef(rootId, area);
        const placed = systems.length > 0 ? placeInSystem(systems, path) : undefined;
        if (placed) {
            systemOfRef.set(n.ref, { system: placed.system });
            if (n.kind === 'file') {
                n.system = placed.system;
                if (placed.app !== undefined) n.app = placed.app;
                if (placed.copyOf !== undefined) n.copyOf = placed.copyOf;
            }
        }
    }
    for (const e of g.edges.values()) {
        const from = g.nodes.get(e.from), to = g.nodes.get(e.to);
        const reg = from && registries.get(from.pack);
        // A symbol-level edge restates its file's import: the layer verdict (and its finding) is the import's alone.
        if (!from || !to || !reg || from.pack !== to.pack || isSymbolEdgeKind(e.kind)) continue;
        // Layers are a system's own: a reference into another system is neither upward nor skipping.
        if (crossesSystems(systemOfRef.get(from.ref) ?? from, systemOfRef.get(to.ref) ?? to)) continue;
        const verdict = verdictOf(from.partition, to.partition, reg);
        if (verdict) e.verdict = verdict;
    }
}

function finalNode(n: KNode): KNode {
    const badges = n.badges && Object.keys(n.badges).length
        ? Object.fromEntries(Object.keys(n.badges).sort(compareStr).map((k) => [k, n.badges![k]!]))
        : undefined;
    return {
        ref: n.ref, kind: n.kind, label: n.label, pack: n.pack,
        ...(n.partition !== undefined ? { partition: n.partition } : {}),
        ...(n.area !== undefined ? { area: n.area } : {}),
        ...(n.system !== undefined ? { system: n.system } : {}),
        ...(n.app !== undefined ? { app: n.app } : {}),
        ...(n.copyOf !== undefined ? { copyOf: n.copyOf } : {}),
        importance: n.importance, origin: n.origin,
        ...(n.sourceHash !== undefined ? { sourceHash: n.sourceHash } : {}),
        ...(n.stale ? { stale: true } : {}),
        ...(badges ? { badges } : {}),
    };
}

export function finalEdge(e: KEdge): KEdge {
    return {
        from: e.from, to: e.to, kind: e.kind, weight: round6(e.weight), origin: e.origin,
        ...(e.confidence !== undefined ? { confidence: round6(e.confidence) } : {}),
        ...(e.verdict ? { verdict: e.verdict } : {}),
        ...(e.cycle ? { cycle: true } : {}),
        ...(e.stale ? { stale: true } : {}),
        ...(e.sites?.length ? { sites: e.sites } : {}),
    };
}
