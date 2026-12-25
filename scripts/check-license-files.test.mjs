/** The licence guard's rule, pinned. Run with plain `node --test`. */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { licenseProblems } from "./check-license-files.mjs";

const LICENSE = readFileSync(new URL("../LICENSE", import.meta.url), "utf8").replaceAll("\r\n", "\n");
const check = (tree) => licenseProblems(Object.keys(tree), (file) => tree[file] ?? null);

test("the root text passes with either line ending; a private package needs none", () => {
  assert.deepEqual(check({ LICENSE: LICENSE.replaceAll("\n", "\r\n"), "a/package.json": '{"license":"MIT"}', "a/LICENSE": LICENSE, "b/package.json": '{"private":true}' }), []);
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
    assert.deepEqual(check({ LICENSE: LICENSE.replace(from, to) }), ["LICENSE is not the standard text"], from);
  }
});

test("regression: a publishable package without \"MIT\" or without a LICENSE fails", () => {
  for (const manifest of ["{}", '{"license":"mit"}', '{"license":"UNLICENSED"}']) {
    const problems = check({ LICENSE, "a/package.json": manifest });
    assert.equal(problems.length, 2, manifest);
    assert.equal(problems[1], "a/LICENSE is missing");
  }
});
