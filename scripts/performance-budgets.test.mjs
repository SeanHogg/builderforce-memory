import test from 'node:test';
import assert from 'node:assert/strict';
import { findings } from './performance-budgets.mjs';

test('permits flat or decreasing work at the startup limit', () => {
    const small = { bytes: 80, steps: 20 };
    assert.deepEqual(findings({ modules: 76, queries: [
        { mode: 'exact', small, large: { bytes: 80, steps: 19 } },
    ] }), []);
});

test('reports startup, allocation and iteration growth independently', () => {
    const small = { bytes: 80, steps: 20 };
    const issues = findings({ modules: 77, queries: [
        { mode: 'exact', small, large: { bytes: 88, steps: 20 } },
        { mode: 'graph', small, large: { bytes: 80, steps: 21 } },
    ] });
    assert.deepEqual(issues.map(i => [i.rule, i.target]), [
        ['startup-module-count', 'local backend'],
        ['filtered-query-bytes', 'exact'],
        ['filtered-query-steps', 'graph'],
    ]);
});
