/**
 * File operations shared by async servers and synchronous host APIs.
 * Native promises suspend the workflow. Injected synchronous ports return
 * their result immediately, including when the standalone hook runs.
 */
export type FileSteps<T> = Generator<Promise<unknown>, T, unknown>;

export function* step<T>(value: T): FileSteps<Awaited<T>> {
    if (value && typeof (value as unknown as Promise<unknown>).then === "function") {
        return (yield value as unknown as Promise<unknown>) as Awaited<T>;
    }
    return value as Awaited<T>;
}

export function runSync<T>(steps: FileSteps<T>): T {
    const result = steps.next();
    if (!result.done) throw new TypeError("Synchronous file operation received a promise");
    return result.value;
}

export async function runAsync<T>(steps: FileSteps<T>): Promise<T> {
    let result = steps.next();
    while (!result.done) {
        let value: unknown;
        try {
            value = await result.value;
        } catch (error) {
            result = steps.throw(error);
            continue;
        }
        result = steps.next(value);
    }
    return result.value;
}
