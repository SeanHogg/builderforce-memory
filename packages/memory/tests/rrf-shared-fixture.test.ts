/**
 * tests/rrf-shared-fixture.test.ts
 * memory `fusion.ts` is the ONLY TypeScript RRF. This pins it to the fixture the native Rust
 * `bf-index` (builderforce-inference `search.rs`) also asserts, so the two cannot drift.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { reciprocalRankFusion, RRF_DEFAULT_K } from '../src/retrieval/fusion.js';

interface FusionCase {
    name: string;
    lists: string[][];
    expectedOrder: string[];
    expectedScores: Record<string, number>;
}
interface FusionFixture { k: number; cases: FusionCase[] }

const fixture: FusionFixture = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'tests/fixtures/rrf-fusion.json'), 'utf8'),
);

test('regression: the shared fixture damping constant is the canonical default', () => {
    expect(fixture.k).toBe(RRF_DEFAULT_K);
});

for (const c of fixture.cases) {
    test(`shared RRF fixture: ${c.name}`, () => {
        const fused = reciprocalRankFusion(c.lists.map((ids) => ({ ids })), fixture.k);
        expect(fused.map((h) => h.id)).toEqual(c.expectedOrder);
        for (const hit of fused) {
            expect(hit.score).toBeCloseTo(c.expectedScores[hit.id]!, 5);
        }
    });
}
