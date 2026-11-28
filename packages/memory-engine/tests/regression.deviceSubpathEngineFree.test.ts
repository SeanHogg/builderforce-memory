/**
 * tests/regression.deviceSubpathEngineFree.test.ts — `./device` is read by a page, a Worker,
 * a Cloudflare Worker and Node, so it must never reach the engine root, the WGSL kernels,
 * a package or a `node:` builtin (the same hold as `./ml/tasks/check-scheduler`). It walks
 * the real import graph, and checks the package exports the subpath.
 */
import ts from "typescript";

interface Fs { existsSync(p: string): boolean; readFileSync(p: string, enc: "utf8"): string }
interface Path { dirname(p: string): string; join(...p: string[]): string; resolve(...p: string[]): string; sep: string }
const fs: Fs = await import("node:" + "fs");
const path: Path = await import("node:" + "path");
const { existsSync, readFileSync } = fs;
const { dirname, join, resolve, sep } = path;

const PACKAGE_DIR: string = (globalThis as unknown as { process: { cwd(): string } }).process.cwd();
const ENGINE_SRC = join(PACKAGE_DIR, "src");
const ENTRY = join(ENGINE_SRC, "device", "index.ts");

function specifiersOf(file: string): string[] {
  return ts.preProcessFile(readFileSync(file, "utf8"), true, true).importedFiles.map((f) => f.fileName);
}

function resolveRelative(from: string, specifier: string): string {
  const base = resolve(dirname(from), specifier.replace(/\.js$/, ""));
  for (const candidate of [`${base}.ts`, join(base, "index.ts")]) if (existsSync(candidate)) return candidate;
  throw new Error(`unresolved ${specifier} from ${from}`);
}

function closure(entry: string): { files: Set<string>; bare: string[] } {
  const files = new Set<string>();
  const bare: string[] = [];
  const pending = [entry];
  while (pending.length) {
    const file = pending.pop()!;
    if (files.has(file)) continue;
    files.add(file);
    for (const specifier of specifiersOf(file)) {
      if (specifier.startsWith(".")) pending.push(resolveRelative(file, specifier));
      else bare.push(specifier);
    }
  }
  return { files, bare };
}

describe("regression: ./device never loads the engine", () => {
  test("regression: the subpath stays inside src/device (no root index, no packages, no node:, no kernels)", () => {
    const { files, bare } = closure(ENTRY);
    expect(files.has(join(ENGINE_SRC, "index.ts"))).toBe(false);
    expect(bare).toEqual([]);
    expect([...files].filter((f) => !f.startsWith(join(ENGINE_SRC, "device") + sep))).toEqual([]);
  });

  test("the engine package exports that subpath", () => {
    const pkg = JSON.parse(readFileSync(join(PACKAGE_DIR, "package.json"), "utf8")) as { exports: Record<string, { import?: string; types?: string }> };
    expect(pkg.exports["./device"]).toEqual({ types: "./dist/device/index.d.ts", import: "./dist/device/index.js" });
  });
});
