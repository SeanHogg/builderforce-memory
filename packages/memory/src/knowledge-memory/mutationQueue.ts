/**
 * knowledge-memory/mutationQueue.ts — the per-id mutation chain.
 *
 * Ingest/remove of the same id run strictly in CALL order, so the last call wins in the
 * index AND in persistence (a slow embed of an older version can never overwrite a newer
 * one). Different ids run concurrently.
 */

export type SerializeById = <T>(id: string, task: () => Promise<T>) => Promise<T>;

export function createMutationQueue(): SerializeById {
    const tails = new Map<string, Promise<unknown>>();
    return function serialize<T>(id: string, task: () => Promise<T>): Promise<T> {
        const run = (tails.get(id) ?? Promise.resolve()).then(task, task);
        const tail = run.then(
            () => undefined,
            () => undefined,
        );
        tails.set(id, tail);
        void tail.then(() => {
            if (tails.get(id) === tail) tails.delete(id);
        });
        return run;
    };
}
