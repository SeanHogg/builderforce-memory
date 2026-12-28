// Run after pnpm build with Node 22.15+ and a local Builderforce.ai checkout.
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import ts from 'typescript';

const repo = fileURLToPath(new URL('../', import.meta.url));
const args = process.argv.slice(2);
const runtimeOnly = args.includes('--runtime-only');
const checkout = args.find(arg => arg !== '--runtime-only') ?? resolve(repo, '../Builderforce.ai');
const packages = pathToFileURL(resolve(checkout, 'packages') + '/');
const { scanRuntimePerformance } = await import(new URL('agent-tools/src/scan/node/runtimePerformance.mjs', packages));
const report = scanRuntimePerformance(resolve(repo, 'scripts/performance-probes.mjs'));
console.log(JSON.stringify(report));
if (runtimeOnly) process.exitCode = report.total ? 1 : 0;
else await scanSource();

async function scanSource() {
    const source = new URL('agent-tools/src/run-delta/', packages);
    const local = new URL('../packages/memory/dist/', import.meta.url);

    // Run Delta is private TypeScript workspace source. Resolve only its
    // workspace imports here, without rebuilding or installing either checkout.
    registerHooks({
        resolve(specifier, context, next) {
            if (context.parentURL?.startsWith(packages.href)) {
                if (specifier.startsWith('@builderforce/')) {
                    const [, pkg, ...sub] = specifier.split('/');
                    specifier = new URL([pkg, 'src', ...sub, 'index.ts'].join('/'), packages).href;
                } else if (specifier.startsWith('@seanhogg/builderforce-memory/')) {
                    specifier = new URL(specifier.split('/').slice(2).join('/') + '/index.js', local).href;
                } else if (specifier.startsWith('.')) {
                    specifier = specifier.replace(/\.js$/, '.ts');
                }
            }
            return next(specifier, context);
        },
        load(url, context, next) {
            if (!url.startsWith(packages.href) || !url.endsWith('.ts')) return next(url, context);
            const source = ts.transpile(fs.readFileSync(new URL(url), 'utf8'), {
                target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext,
            });
            return { shortCircuit: true, format: 'module', source };
        },
    });

    const { DEFAULT_REGISTRIES: registries } = await import(new URL('registry/defaults.ts', source));
    const after = new Map();
    for (const name of fs.globSync('packages/*/src/**/*.ts', { cwd: repo }).sort()) {
        if (name.endsWith('.test.ts')) continue;
        const path = name.replaceAll('\\', '/');
        after.set(path, { path, text: fs.readFileSync(resolve(repo, path), 'utf8') });
    }
    const input = { registries, after, before: new Map(), changed: [...after.values()] };
    let total = report.total;
    for (const key of ['ioInLoop', 'syncIo', 'unboundedQuery', 'cacheBypass', 'nestedIteration',
        'superlinearInLoop', 'regexRedos', 'bundleWeight', 'renderHot']) {
        const folder = key === 'ioInLoop' || key === 'syncIo' ? 'rules/' : 'rules/performance/';
        const rule = (await import(new URL(folder + key + '.ts', source)))[key];
        const result = await rule.derive(input);
        console.log(rule.id, result.after.length);
        for (const finding of result.after) {
            const { path, line } = finding.evidence[0];
            console.log(' ', path + ':' + line, finding.params.key);
        }
        total += result.after.length;
    }
    console.log({ files: after.size, total });
    if (total) process.exitCode = 1;
}
