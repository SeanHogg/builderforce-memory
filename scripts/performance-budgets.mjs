import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

export function findings({ modules, queries }) {
    const issues = [];
    if (modules > 76) issues.push({ rule: 'startup-module-count', target: 'local backend', actual: modules, limit: 76 });
    for (const { mode, small, large } of queries) {
        for (const metric of ['bytes', 'steps']) {
            if (large[metric] > small[metric]) {
                issues.push({ rule: 'filtered-query-' + metric, target: mode, actual: large[metric], limit: small[metric] });
            }
        }
    }
    return issues;
}

export function checkBudgets() {
    const probe = fileURLToPath(new URL('./performance-probes.mjs', import.meta.url));
    const metrics = JSON.parse(execFileSync(process.execPath, [probe], { encoding: 'utf8' }));
    const issues = findings(metrics);
    console.log('performance metrics', JSON.stringify(metrics));
    for (const issue of issues) console.log(issue.rule, issue.target, issue.actual, 'exceeds', issue.limit);
    return issues.length;
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
    const total = checkBudgets();
    console.log({ total });
    if (total) process.exitCode = 1;
}
