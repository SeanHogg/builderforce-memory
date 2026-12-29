/**
 * Retrieval layer — chunking, BM25, rank and score fusion, MMR, recency decay, the
 * similarity primitives they rest on, the HybridRetriever, the ONE total order every
 * ranker returns (`compareHits`), and the deterministic knowledge index.
 *
 * Zero-dependency and engine-free: this is the `@seanhogg/builderforce-memory/retrieval`
 * subpath, which a Cloudflare Worker, Node and the browser can all import without
 * pulling the WebGPU engine. Every host ranks with THESE functions rather than a copy.
 */

export { cosineSimilarity, jaccardSimilarity, tokenize } from '../similarity/index.js';

export { RECALL_STOPWORDS, contentTokens, foldPlural } from './recallTerms.js';
export { webIndexTokens, WEB_INDEX_TOKENIZER_VERSION, WEB_INDEX_MAX_TERM_LENGTH } from './webIndexTerms.js';
export {
    RECALL_RELEVANCE_FLOORS,
    RECALL_MAX_QUERY_TERMS,
    recallQueryTerms,
    termMatches,
    requiredTermMatches,
    clearsRelevanceFloor,
    isListingQuery,
    relevancePredicate,
    filterRelevant,
} from './recallRelevance.js';
export type { RelevanceFloors, RelevanceAccessors } from './recallRelevance.js';

export { chunkText } from './chunk.js';
export type { Chunk, ChunkOptions } from './chunk.js';

export { bm25Search, bm25Idf, bm25LengthNorm, bm25TermScore, BM25_DEFAULT_K1, BM25_DEFAULT_B } from './bm25.js';
export type { Bm25Doc, Bm25Hit, Bm25Options, Bm25Tokenizer } from './bm25.js';

export { reciprocalRankFusion, rrfTerm, RRF_DEFAULT_K } from './fusion.js';
export type { RankedList, FusedHit } from './fusion.js';

export { mmrSelect, maximalMarginalRelevance, textMaximalMarginalRelevance } from './mmr.js';
export type { MmrSelectOptions, MmrCandidate, TextMmrItem } from './mmr.js';

export {
    DEFAULT_HYBRID_VECTOR_WEIGHT,
    DEFAULT_HYBRID_TEXT_WEIGHT,
    normalizeHybridWeights,
    hybridScore,
    bm25RankToScore,
    fuseHybridArms,
} from './weightedFusion.js';
export type { HybridWeights, HybridArmScores } from './weightedFusion.js';

export { toDecayLambda, calculateTemporalDecayMultiplier, applyTemporalDecayToScore, decayWeight } from './decay.js';

export { hybridRetrieve, hybridRetrieveAsync } from './HybridRetriever.js';
export type {
    RetrievalCandidate,
    HybridQuery,
    HybridRetrieveOptions,
    HybridHit,
} from './HybridRetriever.js';
export { rankArms, rankArmsReranked } from './hybridRank.js';
export type { HybridArms, RankedArm, HybridRerankOptions } from './hybridRank.js';
export { entityArm, extractEntities } from './entityArm.js';
export { monthIndex, parseTimeWindow } from './timeWindow.js';
export type { TimeWindow } from './timeWindow.js';
export type { ItemReranker } from './rerank.js';
export type { TextEmbedder } from './embedder.js';

export { HnswIndex, denseSearch, levelOf, hashedLevels } from './hnsw.js';
export type { HnswOptions, SearchHit, HnswVector, HnswGraphView } from './hnsw.js';

export * from './dense/index.js';
export { LexicalIndex } from './knowledge-index/lexical.js';
export type { LexicalHit, LexicalIndexOptions } from './knowledge-index/lexical.js';

export {
    compareHits,
    compareDenseHits,
    compareScoreThenId,
    compareIds,
    quantizeScore,
    DENSE_SCORE_QUANTUM,
    LEXICAL_SCORE_QUANTUM,
} from './order.js';
export type { ScoredId } from './order.js';

export * from './knowledge-index/index.js';
