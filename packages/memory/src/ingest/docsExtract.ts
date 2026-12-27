/**
 * ingest/docsExtract.ts — the knowledge-graph `extract` of the builtin text parsers
 * (markdown, HTML, plain text). PRD 38 §4.5, the docs pack.
 *
 * Pure: a function of the source text, its root-relative path (`source.id`), the parsed
 * sections and the extract context. Emits, all with `origin: 'extracted'`:
 *
 *   • a `file` node, and a `section` node per heading breadcrumb, joined by `contains`;
 *   • `links` edges for relative markdown links (inline and reference-style), `[[wiki]]`
 *     links (beside the linking file, marked `byName` so `buildGraph` can re-point them to
 *     the one file of that name anywhere in the root) and HTML hrefs, resolved through
 *     `ctx.resolvePath`. A missing target stays an edge, so the graph can report it broken —
 *     as does one outside the root, under a normalized `../…` path; a target written as
 *     directory navigation (`.`, `./`, `..`, `/`, anything ending in `/`) is no file link;
 *   • text before the first markdown heading (or a file with none) is a `section` too, under
 *     the reserved ref `#~preamble` (no heading slug can equal it), so it is judged and
 *     carded like any other;
 *   • `mentions` edges where a section's normalized text contains a known entity key;
 *   • keys: path, basename, heading slugs and front-matter values.
 *
 * A section node carries `badges.section` (its index in the parser's output) so the review
 * can hand exactly that text to judgement, and `badges.excerpt` for the index card.
 */

import type { ExtractContext, Extracted, KEdge, KNode, NodeRef } from '../knowledge/model.js';
import { basenameOf, compareStr, normalizeKey, slugOf, srcRef, walkRelative } from '../knowledge/refs.js';
import { fenceMask, isListItemLine } from './fences.js';
import { hashText } from './hash.js';
import { CONTENT_HASH_FIELD, type ParsedSection, type SourceDocument } from './types.js';

export const DOCS_PACK_ID = 'docs';
/** Badge: index of the section in the parser's output. */
export const SECTION_INDEX_BADGE = 'section';
/**
 * Cap on a whole section ref (`fileRef#slug`): the API validates refs at 512 characters
 * (`zRef.max(512)`), so leave headroom for a long `fileRef` prefix (`src:${rootId}::${path}`).
 * When a breadcrumb's slug path would exceed it, the slug is truncated and a stable
 * hash discriminator keeps distinct breadcrumbs' refs distinct.
 */
export const MAX_SECTION_REF_LEN = 480;
/** The ref slug of text before a markdown file's first heading. */
const PREAMBLE_SLUG = '~preamble';
const EXCERPT_CHARS = 400;
const BREADCRUMB_SEPARATOR = ' › ';

type Ctx = ExtractContext;

const textOf = (source: SourceDocument): string => (source.content.kind === 'text' ? source.content.text : '');

class ExtractBuilder {
    readonly path: string;
    readonly hash: string;
    readonly fileRef: NodeRef;
    private readonly nodes = new Map<NodeRef, KNode>();
    private readonly edges = new Map<string, KEdge>();
    private readonly keys = new Map<string, { ref: NodeRef; key: string }>();

    constructor(source: SourceDocument, private readonly ctx: Ctx, label?: string) {
        this.path = source.id;
        const stated = source.metadata?.[CONTENT_HASH_FIELD];
        this.hash = typeof stated === 'string' ? stated : hashText(textOf(source));
        this.fileRef = srcRef(ctx.rootId, this.path);
        const base = basenameOf(this.path);
        this.node(this.fileRef, 'file', label || base);
        this.key(this.fileRef, this.path);
        this.key(this.fileRef, base.toLowerCase());
        this.key(this.fileRef, normalizeKey(base.replace(/\.[^.]+$/, '')));
    }

    node(ref: NodeRef, kind: string, label: string, badges?: Record<string, number | string>): KNode {
        const node: KNode = {
            ref, kind, label, pack: DOCS_PACK_ID, importance: 0, origin: 'extracted', sourceHash: this.hash,
            ...(badges ? { badges } : {}),
        };
        this.nodes.set(ref, node);
        return node;
    }

    /** `byName` keeps a by-name link apart from a written one to the same target (only it is re-pointed). */
    edge(from: NodeRef, to: NodeRef, kind: string, byName?: string): void {
        if (from === to) return;
        const id = `${from}\u0000${to}\u0000${kind}${byName === undefined ? '' : `\u0000${byName}`}`;
        const prior = this.edges.get(id);
        if (prior) prior.weight += 1;
        else this.edges.set(id, { from, to, kind, weight: 1, origin: 'extracted', ...(byName !== undefined ? { byName } : {}) });
    }

    key(ref: NodeRef, key: string): void {
        if (key) this.keys.set(`${ref}\u0000${key}`, { ref, key });
    }

    /** A `links` edge to the target, unless it is the root itself (or a folder above it). */
    link(from: NodeRef, target: string, byName?: string): void {
        const clean = target.split('#')[0]!.split('?')[0]!.trim();
        // A scheme (`https:`, `data:`, `mailto:`) or a protocol-relative `//cdn/x.png` is external, never a file of the root.
        if (!clean || clean.startsWith('//') || /^[a-z][a-z0-9+.-]*:/i.test(clean)) return;
        let decoded = clean;
        try { decoded = decodeURI(clean); } catch { /* keep the raw target */ }
        // Written as directory navigation (`.`, `./`, `..`, `/`, `docs/`): a folder, not a file link.
        if (/^[./\\]*$/.test(decoded) || /[/\\]$/.test(decoded)) return;
        const { ups, segments } = walkRelative(this.path, decoded);
        if (segments.length === 0) return;
        // Outside the root: kept as a broken link under its normalized root-relative path, so
        // folders that reach different real files never share a ref.
        const dest = ups > 0
            ? `${'../'.repeat(ups)}${segments.join('/')}`
            : this.ctx.resolvePath(this.path, decoded) ?? segments.join('/');
        if (dest !== this.path) this.edge(from, srcRef(this.ctx.rootId, dest), 'links', byName);
    }

    /** `[[Name]]` (in text already stripped of code by the caller): beside the linking file here; `buildGraph` re-points a bare name to the unique file of that name. */
    wikiLinks(from: NodeRef, text: string): void {
        for (const m of text.matchAll(/\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]/g)) {
            const name = m[1]!.trim();
            if (!name) continue;
            this.link(from, /\.[A-Za-z][A-Za-z0-9]{0,7}$/.test(name) ? name : `${name}.md`, name.includes('/') ? undefined : name);
        }
    }

    /** `mentions` edges where the normalized text contains a known key as whole words. */
    mentions(from: NodeRef, text: string): void {
        if (this.ctx.knownKeys.size === 0) return;
        const padded = ` ${normalizeKey(text)} `;
        const known = [...this.ctx.knownKeys.entries()].sort((a, b) => compareStr(a[0], b[0]));
        for (const [key, ref] of known) {
            if (key && padded.includes(` ${key} `)) this.edge(from, ref, 'mentions');
        }
    }

    /**
     * A whole-body `section` (HTML, plain text): judged like a markdown section. `reserved`
     * (a markdown preamble) uses a ref no heading slug can equal — `slugOf` never yields `~` —
     * so a top-level `# Body` heading keeps `#body`.
     */
    bodySection(index: number, text: string, reserved = false): NodeRef {
        const ref: NodeRef = `${this.fileRef}#${reserved ? PREAMBLE_SLUG : index === 0 ? 'body' : `body-${index + 1}`}`;
        this.node(ref, 'section', basenameOf(this.path), { [SECTION_INDEX_BADGE]: index, excerpt: excerpt(text) });
        this.edge(this.fileRef, ref, 'contains');
        return ref;
    }

    build(): Extracted {
        const byRef = <T extends { ref: NodeRef }>(a: T, b: T) => compareStr(a.ref, b.ref);
        return {
            sourceRef: this.fileRef,
            sourceHash: this.hash,
            nodes: [...this.nodes.values()].sort(byRef),
            edges: [...this.edges.values()].sort((a, b) =>
                compareStr(a.from, b.from) || compareStr(a.to, b.to) || compareStr(a.kind, b.kind)
                || compareStr(a.byName ?? '', b.byName ?? '')),
            keys: [...this.keys.values()].sort((a, b) => byRef(a, b) || compareStr(a.key, b.key)),
        };
    }
}

/** Leading `---` fenced front matter; group 1 is its body. */
const FRONT_MATTER = /^---\r?\n([\s\S]*?)\r?\n---\s*(?:\r?\n|$)/;

/** `key: value` and `- item` front matter between leading `---` fences. */
export function frontMatterOf(text: string): Record<string, string[]> {
    const out: Record<string, string[]> = {};
    const m = FRONT_MATTER.exec(text);
    if (!m) return out;
    let current: string | undefined;
    for (const line of m[1]!.split(/\r?\n/)) {
        const item = /^\s+-\s+(.*)$/.exec(line);
        if (item && current) { out[current]!.push(unquote(item[1]!)); continue; }
        const kv = /^([A-Za-z0-9_.-]+)\s*:\s*(.*)$/.exec(line);
        if (!kv) continue;
        current = kv[1]!;
        const raw = kv[2]!.trim();
        const list = /^\[(.*)\]$/.exec(raw);
        if (!list) { out[current] = raw ? [unquote(raw)] : []; continue; }
        const values: string[] = [];
        for (const part of list[1]!.split(',')) {
            const value = unquote(part);
            if (value) values.push(value);
        }
        out[current] = values;
    }
    return out;
}

function unquote(s: string): string {
    return s.trim().replace(/^["']|["']$/g, '').trim();
}

function excerpt(text: string): string {
    return text.replace(/\s+/g, ' ').trim().slice(0, EXCERPT_CHARS);
}

/**
 * Bound a section slug path so `${fileRef}#${slug}` stays within `MAX_SECTION_REF_LEN`.
 * Headroom is reserved for the occurrence suffix (`-N`); over that, the slug is truncated
 * and a stable hash discriminator of the FULL slug path is appended, so distinct long
 * breadcrumbs still get distinct refs (extractors feed content-hash digests — deterministic,
 * no randomness). A slug that fits is returned unchanged.
 */
function capSectionSlug(slugPath: string, fileRef: NodeRef): string {
    const headroom = fileRef.length + 1 + 4; // `#` + worst-case `-N` occurrence suffix
    const budget = MAX_SECTION_REF_LEN - headroom;
    if (slugPath.length <= budget) return slugPath;
    const discriminator = hashText(slugPath);
    return `${slugPath.slice(0, Math.max(1, budget - discriminator.length - 1))}~${discriminator}`;
}

/** An inline code span: an exact-length backtick run to the same run, never across a blank line. */
const INLINE_CODE = /(?<!`)(`+)(?!`)(?:(?!\n[ \t]*\r?\n)[\s\S])*?(?<!`)\1(?!`)/g;

/**
 * Markdown text with fenced blocks, indented code blocks and inline code blanked, so shell
 * `[[ -f x ]]` tests and links inside code are never read as links. Fences come from the
 * ONE scanner the parser also uses. An indented line is code only after a blank line, a
 * heading or a fence, and never while continuing a list item; `indented: false` (plain text)
 * skips that rule.
 */
export function withoutCode(text: string, opts: { indented?: boolean } = {}): string {
    const indented = opts.indented !== false;
    const lines = text.split('\n');
    const fenced = fenceMask(lines);
    const out: string[] = [];
    let prevBlank = true;
    let inCode = false;
    let inList = false;
    lines.forEach((line, i) => {
        if (fenced[i]) { out.push(''); prevBlank = true; inCode = false; return; }
        const blank = line.trim() === '';
        const indent = /^(?: {4}|\t)/.test(line);
        if (indented && indent && !blank && !inList && (prevBlank || inCode)) {
            inCode = true;
            out.push('');
            prevBlank = false;
            return;
        }
        inCode = false;
        if (isListItemLine(line)) inList = true;
        else if (!blank && !/^[ \t]/.test(line)) inList = false;
        prevBlank = blank;
        out.push(line);
    });
    return out.join('\n').replace(INLINE_CODE, ' ');
}

/** `[text](target)` and the image form `![alt](target)`: both reference the target (an image file is an asset node). */
const MD_LINK = /\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)/g;
/** `[id]: target` definitions (reference-style links); the use is `[text][id]` or `[id][]`. */
const MD_REF_DEF = /^ {0,3}\[([^\]]+)\]:\s*<?(\S+?)>?(?:\s+["'(].*)?[ \t\r]*$/gm;
const MD_REF_USE = /\[([^\]]*)\]\[([^\]]*)\]/g;

/** Reference-link definitions of a whole markdown text, by lower-cased label. */
function refDefinitions(text: string): Map<string, string> {
    const out = new Map<string, string>();
    for (const m of text.matchAll(MD_REF_DEF)) {
        const label = m[1]!.trim().toLowerCase();
        if (!out.has(label)) out.set(label, m[2]!);
    }
    return out;
}

export function extractMarkdown(source: SourceDocument, sections: ParsedSection[], ctx: Ctx): Extracted {
    const b = new ExtractBuilder(source, ctx);
    const fm = frontMatterOf(textOf(source));
    const fileBadges: Record<string, string> = {};
    for (const k of Object.keys(fm).sort(compareStr)) {
        fileBadges[`fm.${k}`] = fm[k]!.join(', ');
        for (const v of fm[k]!) b.key(b.fileRef, normalizeKey(v));
    }
    if (Object.keys(fileBadges).length) b.node(b.fileRef, 'file', fm['title']?.[0] || basenameOf(b.path), fileBadges);

    const refByCrumb = new Map<string, NodeRef>();
    const occurrences = new Map<string, number>();
    const sectionNode = (crumbs: string[], index?: number, text?: string): NodeRef => {
        const slugPath = capSectionSlug(crumbs.map(slugOf).join('/'), b.fileRef);
        const n = (occurrences.get(slugPath) ?? 0) + 1;
        occurrences.set(slugPath, n);
        const ref: NodeRef = `${b.fileRef}#${n > 1 ? `${slugPath}-${n}` : slugPath}`;
        const badges: Record<string, number | string> = { depth: crumbs.length, breadcrumb: crumbs.join(BREADCRUMB_SEPARATOR) };
        if (index !== undefined) badges[SECTION_INDEX_BADGE] = index;
        if (text) badges['excerpt'] = excerpt(text);
        b.node(ref, 'section', crumbs[crumbs.length - 1]!, badges);
        b.key(ref, slugOf(crumbs[crumbs.length - 1]!));
        const parent = crumbs.length > 1 ? refByCrumb.get(crumbs.slice(0, -1).join('\u0000')) : b.fileRef;
        b.edge(parent ?? b.fileRef, ref, 'contains');
        refByCrumb.set(crumbs.join('\u0000'), ref);
        return ref;
    };

    const refs = refDefinitions(textOf(source));
    sections.forEach((section, index) => {
        const headingPath = section.metadata?.['headingPath'];
        let from: NodeRef;
        if (typeof headingPath === 'string' && headingPath) {
            const crumbs = headingPath.split(BREADCRUMB_SEPARATOR);
            // Headings with no body of their own are not emitted by the parser; recover them.
            for (let k = 1; k < crumbs.length; k++) {
                if (!refByCrumb.has(crumbs.slice(0, k).join('\u0000'))) sectionNode(crumbs.slice(0, k));
            }
            from = sectionNode(crumbs, index, section.text);
        } else {
            // Text before the first heading (or a file with none) is judged like a section;
            // a preamble that is only front matter is the file's, not a section.
            const body = section.text.replace(FRONT_MATTER, '').trim();
            from = body ? b.bodySection(index, body, true) : b.fileRef;
        }
        const prose = withoutCode(section.text);
        for (const m of prose.matchAll(MD_LINK)) {
            if (!m[1]!.startsWith('#')) b.link(from, m[1]!);
        }
        for (const m of prose.matchAll(MD_REF_USE)) {
            const target = refs.get((m[2] || m[1] || '').trim().toLowerCase());
            if (target && !target.startsWith('#')) b.link(from, target);
        }
        b.wikiLinks(from, prose);
        b.mentions(from, section.text);
    });
    return b.build();
}

/** The first `href` / `src` / `xlink:href` of an `<a>`, `<img>`, `<source>`, `<link>` or svg `<image>` tag: a file the page references. */
const HTML_REF = /<(?:a|img|source|link|image)(?=\s)[^>]*?\s(?:xlink:)?(?:href|src)\s*=\s*["']([^"']+)["']/gi;

export function extractHtml(source: SourceDocument, sections: ParsedSection[], ctx: Ctx): Extracted {
    const title = sections[0]?.metadata?.['htmlTitle'];
    const b = new ExtractBuilder(source, ctx, typeof title === 'string' ? title : undefined);
    if (typeof title === 'string' && title) b.key(b.fileRef, normalizeKey(title));
    for (const m of textOf(source).matchAll(HTML_REF)) {
        if (!m[1]!.startsWith('#')) b.link(b.fileRef, m[1]!);
    }
    sections.forEach((section, index) => b.mentions(b.bodySection(index, section.text), section.text));
    return b.build();
}

export function extractPlainText(source: SourceDocument, sections: ParsedSection[], ctx: Ctx): Extracted {
    const b = new ExtractBuilder(source, ctx);
    sections.forEach((section, index) => {
        const from = b.bodySection(index, section.text);
        b.wikiLinks(from, section.text);
        b.mentions(from, section.text);
    });
    return b.build();
}
