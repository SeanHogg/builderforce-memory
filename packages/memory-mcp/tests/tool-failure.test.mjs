/**
 * tests/tool-failure.test.mjs — one error text for every tool whose handler throws.
 *
 * The memory tools and the experience tools each wrote their own "<tool> failed: <err>" string; both now go
 * through `failTool(name, err)`, so the text and the `isError` flag are the same shape everywhere. An Error
 * contributes its message only. Success payloads (prose vs JSON) are not this file's concern.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { buildMemoryTools } from "../dist/index.js";

const boom = async () => {
  throw new Error("backend down");
};

test("regression: a throwing memory tool reports `<tool> failed: <error>` with isError", async () => {
  const backend = { recall: boom, get: boom, recallByTag: boom, remember: boom, forget: boom, list: boom };
  const tools = buildMemoryTools(backend);

  const recall = tools.find((t) => t.name === "memory_recall");
  assert.ok(recall, "memory_recall should be registered");
  const res = await recall.handler({ query: "anything" });

  assert.equal(res.isError, true);
  // MEM-G117: the failure names the tool as the model sees it (`memory_recall`), not a bare `recall`.
  // An Error contributes its message only (`memoryFailureText`), never `Error: backend down`.
  assert.equal(res.content[0].text, "memory_recall failed: backend down");
});

/** The failTool shape every caller module must produce: an error result, `<name> failed: <error>`. */
const assertFailTool = (res, name) => {
  assert.equal(res.isError, true);
  assert.equal(res.content.length, 1);
  assert.equal(res.content[0].type, "text");
  assert.equal(res.content[0].text, `${name} failed: backend down`);
};

const toolNamed = (tools, name) => {
  const found = tools.find((t) => t.name === name);
  assert.ok(found, `${name} should be registered`);
  return found;
};

test("regression: the compaction tools report `compact failed:` / `restore failed:` through failTool", async () => {
  const backend = { recall: boom, get: boom, recallByTag: boom, remember: async () => {}, list: boom };
  const tools = buildMemoryTools(backend);

  assertFailTool(await toolNamed(tools, "memory_compact").handler({ keys: ["some-key"] }), "compact");
  assertFailTool(
    await toolNamed(tools, "memory_restore").handler({ json: JSON.stringify([{ key: "some-key", content: "the original text" }]) }),
    "restore",
  );
});

test("regression: the gateway cost tools report `token_usage failed:` / `model_efficiency failed:` through failTool", async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = boom;
  try {
    const tools = buildMemoryTools({ recall: boom, get: boom, recallByTag: boom, list: boom }, {
      gatewayUrl: "https://gateway.invalid",
      gatewayApiKey: "bfk_test",
    });
    assertFailTool(await toolNamed(tools, "token_usage").handler({}), "token_usage");
    assertFailTool(await toolNamed(tools, "model_efficiency").handler({}), "model_efficiency");
  } finally {
    globalThis.fetch = realFetch;
  }
});

test("regression: an experience tool whose store throws reports `<tool> failed:` through failTool", async () => {
  const experience = { store: { snapshot: boom }, engine: {}, memoryFile: "m.json", file: "e.json", episodesDir: "episodes" };
  const tools = buildMemoryTools({ recall: boom, get: boom, recallByTag: boom, list: boom }, { experience });

  assertFailTool(await toolNamed(tools, "experience_info").handler({}), "experience_info");
});
