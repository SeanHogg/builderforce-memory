/** memory_history: past versions through the durable backend, and what must NOT create one. */
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { buildMemoryTools, createLocalMemoryStoreBackend } from "../dist/index.js";

let db = 0;
const root = fs.mkdtempSync(path.join(os.tmpdir(), "bfmem-history-"));
test.after(() => fs.rmSync(root, { recursive: true, force: true }));
const tempFile = () => path.join(fs.mkdtempSync(path.join(root, "s-")), "memory.json");
const open = (persistFile, opts = {}) =>
  createLocalMemoryStoreBackend({ persistFile, dbName: `history-${db++}`, semanticRecall: false, log: () => {}, ...opts });
const readJson = (file) => JSON.parse(fs.readFileSync(file, "utf8"));
const contents = async (backend, key) => (await backend.history(key)).map((v) => v.content);
const call = async (backend, name, args, opts) => {
  const result = await buildMemoryTools(backend, opts).find((t) => t.name === name).handler(args);
  return { text: result.content[0].text, isError: result.isError === true };
};

test("versions survive a restart, and another process's edit adds none", async () => {
  const file = tempFile();
  const first = await open(file);
  await first.remember({ key: "city", content: "Paris" });
  await first.remember({ key: "city", content: "Rome" });
  const kept = await first.history("city");
  assert.deepEqual(kept.map((v) => v.content), ["Paris", "Rome"]);

  const second = await open(file);
  assert.deepEqual(await second.history("city"), kept);

  const rows = readJson(file);
  rows[0].content = "Rome, Italy";
  fs.writeFileSync(file, JSON.stringify(rows));
  assert.deepEqual(await contents(second, "city"), ["Paris", "Rome, Italy"]);
});

test("malformed history rows in the shared file are dropped", async () => {
  const file = tempFile();
  const good = { content: "a", validFrom: 1, validTo: 2 };
  fs.writeFileSync(file, JSON.stringify([
    { key: "k", content: "b", timestamp: 2, history: [null, 3, { content: 4, validFrom: 1, validTo: 2 }, { content: "x" }, good] },
    { key: "bad", content: "c", timestamp: 2, validFrom: "soon", history: "none" },
  ]));
  const backend = await open(file);
  assert.deepEqual(await backend.history("k"), [good, { content: "b", validFrom: 2 }]);
  assert.deepEqual(await backend.history("bad"), [{ content: "c", validFrom: 2 }]);
});

test("compaction adds no version, and the current one still reads in full", async () => {
  const backend = await open(tempFile());
  const body = "The gateway mints tenant JWTs from the workspace key.\n" + "More detail about the rotation. ".repeat(10);
  await backend.remember({ key: "jwt", content: body });
  const done = await call(backend, "memory_compact", { keys: ["jwt"] }, { recallProbe: { answer: async () => "JWTs" } });
  assert.match(done.text, /Compacted 1/);
  assert.deepEqual(await contents(backend, "jwt"), [body]);

  await backend.remember({ key: "jwt", content: "The gateway uses opaque tokens." });
  assert.match((await call(backend, "memory_history", { key: "jwt" })).text, /absorbed→Evermind.*compacted: only this summary/);
});

test("historyLimit bounds the versions, and 0 keeps none", async () => {
  const two = await open(tempFile(), { historyLimit: 2 });
  const none = await open(tempFile(), { historyLimit: 0 });
  for (const backend of [two, none]) for (const content of ["1", "2", "3", "4"]) await backend.remember({ key: "k", content });
  assert.deepEqual(await contents(two, "k"), ["2", "3", "4"]);
  assert.deepEqual(await contents(none, "k"), ["4"]);
});

test("memory_history lists newest first, answers a point in time, clips and caps", async () => {
  const file = tempFile();
  const day = (d) => Date.UTC(2026, 0, d);
  fs.writeFileSync(file, JSON.stringify([{ key: "k", content: "third", timestamp: day(3), history: [
    { content: "f".repeat(200), validFrom: day(1), validTo: day(2) }, { content: "second", validFrom: day(2), validTo: day(3) },
  ] }]));
  const backend = await open(file);
  const { text } = await call(backend, "memory_history", { key: "k" }, { maxResults: 2 });
  assert.match(text, /^k: 2 of 3 version\(s\)\.\n.*→ now: third\n.*: second$/);
  assert.match((await call(backend, "memory_history", { key: "k", at: "2026-01-02" })).text, /: second$/);
  assert.match((await call(backend, "memory_history", { key: "k", at: "2026-01-01T12:00:00Z" }, { maxContentChars: 80 })).text, /: f{80}…$/);
  assert.match((await call(backend, "memory_history", { key: "k", at: "2025-12-31" })).text, /No version/);
  assert.match((await call(backend, "memory_history", { key: "nope" })).text, /No memory found/);
});

test("memory_history rejects a bad key or time, and is absent without backend support", async () => {
  const backend = await open(tempFile());
  await backend.remember({ key: "k", content: "v" });
  for (const args of [{}, { key: " " }, { key: 5 }, { key: "k", at: "last week" }, { key: "k", at: "2026-13-45" }, { key: "k", at: "2026-01-01T09:00" }, { key: "k", at: 5 }]) {
    assert.equal((await call(backend, "memory_history", args)).isError, true, JSON.stringify(args));
  }
  const plain = { recall: async () => [], get: async () => undefined, recallByTag: async () => [] };
  assert.ok(!buildMemoryTools(plain).some((t) => t.name === "memory_history"));
});
