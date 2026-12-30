/** The licence guard's rule, pinned. Run with plain `node --test`. */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { licenseProblems } from "./check-license-files.mjs";

const LICENSE = readFileSync(new URL("../LICENSE", import.meta.url), "utf8").replaceAll("\r\n", "\n");
const NOTICE = "# Attribution\n\nKeep the notice.\n";
const check = (tree) => licenseProblems(Object.keys(tree), (file) => tree[file] ?? null);

test("the root text passes with either line ending; a private package needs none", () => {
  assert.deepEqual(check({ LICENSE: LICENSE.replaceAll("\n", "\r\n"), "NOTICE.md": NOTICE, "a/package.json": '{"license":"MIT"}', "a/LICENSE": LICENSE, "a/NOTICE.md": NOTICE.replaceAll("\n", "\r\n"), "b/package.json": '{"private":true}' }), []);
});

test("regression: altered licence text fails", () => {
  for (const [from, to] of [
    ["without restriction", "for non-commercial use only"],
    ["2026 Sean Hogg", "2026 Sean Hogg\nCopyright (c) 2026 Someone Else"],
    ["2026", "1999"],
    ["shall be included", "may be included"],
    ["THE SOFTWARE IS PROVIDED \"AS IS\"", ""],
    ["SOFTWARE.\n", "SOFTWARE.\nOne more condition.\n"],
  ]) {
    assert.ok(LICENSE.includes(from), from);
    assert.deepEqual(check({ LICENSE: LICENSE.replace(from, to), "NOTICE.md": NOTICE }), ["LICENSE is not the standard text"], from);
  }
});

test("regression: a publishable package without \"MIT\" or without a LICENSE fails", () => {
  for (const manifest of ["{}", '{"license":"mit"}', '{"license":"UNLICENSED"}']) {
    const problems = check({ LICENSE, "NOTICE.md": NOTICE, "a/package.json": manifest, "a/NOTICE.md": NOTICE });
    assert.equal(problems.length, 2, manifest);
    assert.equal(problems[1], "a/LICENSE is missing");
  }
});

test("regression: a missing, altered or unshipped NOTICE.md fails", () => {
  const tree = { LICENSE, "NOTICE.md": NOTICE, "a/package.json": '{"license":"MIT","files":["dist","NOTICE.md"]}', "a/LICENSE": LICENSE, "a/NOTICE.md": NOTICE };
  assert.deepEqual(check(tree), []);
  for (const [change, problem] of [
    [{ "NOTICE.md": undefined }, "NOTICE.md is missing"],
    [{ "a/NOTICE.md": undefined }, "a/NOTICE.md is missing"],
    [{ "a/NOTICE.md": NOTICE + "One more condition.\n" }, "a/NOTICE.md differs from the root one"],
    [{ "a/package.json": '{"license":"MIT","files":["dist"]}' }, 'a/package.json: "files" leaves out NOTICE.md'],
  ]) {
    assert.deepEqual(check({ ...tree, ...change }), [problem], problem);
  }
});
