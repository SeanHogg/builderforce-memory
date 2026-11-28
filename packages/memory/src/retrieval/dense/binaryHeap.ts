/**
 * binaryHeap.ts — the ONE binary heap behind every best-first walk in the package
 * (the HNSW layer search, the knowledge index's CSR graph walk and its exact code scan).
 *
 * The root is the element for which `before(a, b)` holds against all others.
 */
export class BinaryHeap<T> {
    private readonly items: T[] = [];

    constructor(private readonly before: (a: T, b: T) => boolean) {}

    get size(): number {
        return this.items.length;
    }

    peek(): T | undefined {
        return this.items[0];
    }

    push(item: T): void {
        const a = this.items;
        a.push(item);
        let i = a.length - 1;
        while (i > 0) {
            const parent = (i - 1) >> 1;
            if (!this.before(a[i]!, a[parent]!)) break;
            [a[i], a[parent]] = [a[parent]!, a[i]!];
            i = parent;
        }
    }

    pop(): T | undefined {
        const a = this.items;
        if (a.length === 0) return undefined;
        const top = a[0]!;
        const last = a.pop()!;
        if (a.length > 0) {
            a[0] = last;
            let i = 0;
            for (;;) {
                const l = 2 * i + 1;
                const r = l + 1;
                let best = i;
                if (l < a.length && this.before(a[l]!, a[best]!)) best = l;
                if (r < a.length && this.before(a[r]!, a[best]!)) best = r;
                if (best === i) break;
                [a[i], a[best]] = [a[best]!, a[i]!];
                i = best;
            }
        }
        return top;
    }

    /** All items, unordered. */
    toArray(): T[] {
        return this.items.slice();
    }
}
