/**
 * knowledge-memory/retrieve.ts — retrieval over the catalog's persistent indexes.
 *
 * The two arms come from the indexes the catalog keeps (BM25 postings and the dense vector
 * index, both with the metadata filter applied DURING the search); fusion, recency decay and
 * the rerank hook are the package's hybrid pipeline (`rankArmsReranked`), not a copy of it.
 */

import { rankArmsReranked } from '../retrieval/hybridRank.js';
import type { RetrievalCandidate } from '../retrieval/hybridTypes.js';
import type { TextEmbedder } from '../retrieval/embedder.js';
import { RRF_DEFAULT_K } from '../retrieval/fusion.js';
import { referenceOf, type KnowledgeCatalog } from './catalog.js';
import type { EmbedderSpace } from './embedderSpace.js';
import type { KnowledgeHit, RetrieveOptions, StoredKnowledgeDoc } from './types.js';

export interface RetrieveEnv {
    catalog: KnowledgeCatalog;
    embedder: TextEmbedder;
    space: EmbedderSpace;
    clock: () => number;
}

/** Does `doc` pass the kind / metadata / predicate filters of `opts`? */
export function passes(doc: StoredKnowledgeDoc, opts: RetrieveOptions): boolean {
    if (opts.kinds && !opts.kinds.includes(doc.kind)) return false;
    const f = opts.filter;
    if (!f) return true;
    if (typeof f === 'function') return f(doc);
    for (const [k, v] of Object.entries(f)) if (doc.metadata[k] !== v) return false;
    return true;
}

export async function retrieveKnowledge(env: RetrieveEnv, query: string, opts: RetrieveOptions = {}): Promise<KnowledgeHit[]> {
    const { catalog, embedder, space } = env;
    const topK = opts.topK ?? 5;
    const pool = opts.candidatePool ?? 100;
    if (catalog.chunkCount === 0 || topK <= 0) return [];

    const accept = (id: string) => passes(catalog.chunk(id).doc, opts);

    const sparse: Array<{ id: string; score: number }> = [];
    for (const hit of catalog.lexical.search(query)) {
        if (sparse.length >= pool) break;
        if (accept(hit.id)) sparse.push(hit);
    }

    const queryVector = space.inSpace() ? await embedder.embed(query) : undefined;
    const dense =
        queryVector && space.inSpace() && space.validVector(queryVector)
            ? catalog.dense.search(queryVector, pool, accept)
            : [];

    const candidateOf = (id: string): RetrievalCandidate => {
        const { doc, chunk } = catalog.chunk(id);
        return { id, text: chunk.text, vector: chunk.vector, timestamp: doc.updatedAt };
    };

    return rankArmsReranked<KnowledgeHit>({ dense, sparse }, candidateOf, { text: query }, {
        topK,
        candidatePool: pool,
        rrfK: opts.rrfK ?? RRF_DEFAULT_K,
        denseWeight: opts.denseWeight ?? 1,
        sparseWeight: opts.sparseWeight ?? 1,
        recencyHalfLifeDays: opts.recencyHalfLifeDays ?? 0,
        now: opts.now ?? env.clock(),
        rerank: false, // MMR diversity is off: the rerank HOOK below is the caller's reranker
        project: (hit) => {
            const { doc, chunk } = catalog.chunk(hit.id);
            return { chunkId: hit.id, text: chunk.text, score: hit.score, source: referenceOf(doc, chunk), metadata: { ...doc.metadata } };
        },
        ...(opts.rerank ? { reranker: opts.rerank } : {}),
    });
}
