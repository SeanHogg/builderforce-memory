#!/usr/bin/env node
/**
 * Licence guard: every package.json that can be published declares MIT, has the root LICENSE and NOTICE.md beside it,
 * word for word (line endings aside), and ships the notice. The root LICENSE is the pinned one. One `git ls-files`,
 * each file read once.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/** sha256 of the root LICENSE with LF line endings: changing the licence means changing this too. */
export const ROOT_LICENSE_SHA256 = "15a9fcb4b73240d97f28c505842dff8112669d38355e15bf8a2cb0ba98e56fc8";

/** What is wrong with a repo's licence and notice files. `files`: tracked paths; `read`: a file's text, `null` when absent. */
export function licenseProblems(files, read) {
  const problems = [];
  const notice = read("NOTICE.md")?.replaceAll("\r\n", "\n") ?? null;
  if (notice === null) problems.push("NOTICE.md is missing");
  const checkNotice = (dir) => {
    const text = read(`${dir}NOTICE.md`);
    if (text === null) problems.push(`${dir}NOTICE.md is missing`);
    else if (notice !== null && text.replaceAll("\r\n", "\n") !== notice) problems.push(`${dir}NOTICE.md differs from the root one`);
  };
  const check = (dir) => {
    const text = read(`${dir}LICENSE`);
    const hash = text === null ? null : createHash("sha256").update(text.replaceAll("\r\n", "\n")).digest("hex");
    if (hash !== ROOT_LICENSE_SHA256) problems.push(`${dir}LICENSE ${hash ? "is not the standard text" : "is missing"}`);
  };
  check("");
  for (const file of files) {
    if (!/(^|\/)package\.json$/.test(file) || /(^|\/)(vendor|fixtures)\//.test(file)) continue;
    const text = read(file);
    const manifest = text === null ? { private: true } : JSON.parse(text);
    if (manifest.private === true) continue;
    if (manifest.license !== "MIT") problems.push(`${file}: "license" is ${JSON.stringify(manifest.license) ?? "absent"}, not "MIT"`);
    const dir = file.slice(0, -"package.json".length);
    if (dir) {
      check(dir);
      checkNotice(dir);
    }
    if (Array.isArray(manifest.files) && !manifest.files.includes("NOTICE.md")) problems.push(`${file}: "files" leaves out NOTICE.md`);
  }
  return problems;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
  const files = execFileSync("git", ["ls-files", "-z", "--", "*package.json"], { cwd: root, encoding: "utf8" }).split("\0").filter(Boolean);
  const read = (file) => (existsSync(join(root, file)) ? readFileSync(join(root, file), "utf8") : null);
  const problems = licenseProblems(files, read);
  if (problems.length) {
    console.error(`License files: ${problems.length} problem(s).\n  - ${problems.join("\n  - ")}`);
    process.exit(1);
  }
  console.log(`License files: ok (${files.length} manifest(s)).`);
}
