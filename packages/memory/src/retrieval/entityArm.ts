/**
 * retrieval/entityArm.ts — an extra ranking arm that links facts by the names they share.
 *
 * Entities are found by shape (capitalised runs, camelCase, dotted / slashed / dashed
 * identifiers, acronyms), not by a model. A fact scores for each entity the query names;
 * facts that share another entity with the best of those score a little, one hop away.
 *
 * Pure. One inverted map per call; candidates are never compared pairwise.
 */

import { bm25Idf } from './bm25.js';
import type { RankedArm } from './hybridRank.js';
import type { RetrievalCandidate } from './hybridTypes.js';
import { compareHits } from './order.js';
import { contentTokens } from './recallTerms.js';

/** Direct hits whose other entities are followed. */
const HOP_SEEDS = 5;
/** A one-hop fact scores this fraction of the shared entity's IDF. */
const HOP_DECAY = 0.3;
/** An entity in more facts than this links nothing in particular, so it is not followed. */
const MAX_HOP_FANOUT = 20;

/** A word or joined identifier. One greedy pass that always matches, so it stays linear on long runs. */
const TOKEN = /[\p{L}\p{M}\p{N}_]+(?:[./\\-][\p{L}\p{M}\p{N}_]+)*/gu;
const JOINED = /[./\\-]/;
const CAMEL = /\p{Ll}\p{Lu}/u;
const CAPITALISED = /^\p{Lu}/u;
const SAME_RUN_GAP = /^[ \t]+$/;

/** The distinct entities of `text`, normalised with `contentTokens` ("Alice's" → "alice"). */
export function extractEntities(text: string): string[] {
    const spans: string[] = [];
    let run = '';
    let runEnd = 0;
    const closeRun = (): void => {
        if (run) spans.push(run);
        run = '';
    };
    for (const match of text.matchAll(TOKEN)) {
        const token = match[0];
        if (JOINED.test(token) || CAMEL.test(token)) {
            closeRun();
            spans.push(token);
        } else if (CAPITALISED.test(token)) {
            if (run && !SAME_RUN_GAP.test(text.slice(runEnd, match.index))) closeRun();
            run = run ? `${run} ${token}` : token;
            runEnd = match.index + token.length;
        } else {
            closeRun();
        }
    }
    closeRun();
    return [...new Set(spans.map((span) => contentTokens(span).join(' ')).filter(Boolean))];
}

/** Ranks `candidates` by the entities they share with `query`, directly or one hop away; best first. */
export function entityArm(query: string, candidates: readonly RetrievalCandidate[]): RankedArm[] {
    const entitiesOf = new Map(candidates.map((c) => [c.id, c.entities ?? extractEntities(c.text)]));
    const factsOf = new Map<string, string[]>();
    for (const [id, entities] of entitiesOf) {
        for (const entity of entities) {
            const ids = factsOf.get(entity);
            if (ids) ids.push(id);
            else factsOf.set(entity, [id]);
        }
    }
    const idf = (ids: readonly string[]): number => bm25Idf(entitiesOf.size, ids.length);

    // The query is tested against the candidates' vocabulary, so a lowercase query still matches.
    const padded = ` ${contentTokens(query).join(' ')} `;
    const direct = new Map<string, number>();
    const matched = new Set<string>();
    for (const [entity, ids] of factsOf) {
        if (!padded.includes(` ${entity} `)) continue;
        matched.add(entity);
        for (const id of ids) direct.set(id, (direct.get(id) ?? 0) + idf(ids));
    }
    const hits: RankedArm[] = [...direct].map(([id, score]) => ({ id, score })).sort(compareHits);

    const related = new Map<string, number>();
    for (const entity of new Set(hits.slice(0, HOP_SEEDS).flatMap((hit) => entitiesOf.get(hit.id)!))) {
        const ids = factsOf.get(entity)!;
        if (matched.has(entity) || ids.length > MAX_HOP_FANOUT) continue;
        const score = HOP_DECAY * idf(ids);
        for (const id of ids) {
            if (!direct.has(id)) related.set(id, Math.max(related.get(id) ?? 0, score));
        }
    }
    return [...hits, ...[...related].map(([id, score]) => ({ id, score }))].sort(compareHits);
}
