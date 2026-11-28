/**
 * rerank.ts — the ONE reranker shape: a cross-encoder, an LLM judge, a hosted rerank
 * endpoint or any caller's hook. It receives the fused candidates and returns them
 * reordered and/or filtered; the pipeline slices the result to `topK`.
 *
 * `rag`'s passage `Reranker` and the knowledge memory's hit hook are both this type.
 */
export type ItemReranker<T> = (query: string, items: readonly T[]) => readonly T[] | Promise<readonly T[]>;
