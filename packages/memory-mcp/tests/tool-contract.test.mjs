/**
 * tests/tool-contract.test.mjs — MEM-G117: the one memory tool contract (v2).
 *
 * `memory_recall` takes `limit` (was `topK` / `k`), `memory_remember` takes `ttlMs` in milliseconds (the
 * agent-tools tool took `ttl_days`), and every failure is `isError` with `<tool> failed: <message>`.
 * A pre-v2 name is REJECTED naming its replacement, never dropped — and never advertised: the schemas carry
 * only the parameters this server honours, and every transport registers them LOOSE so the handler sees the
 * old name and answers with the contract text.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import {
  buildMcpServer,
  buildMemoryTools,
  createMemoryMcpCatalog,
  createMemoryMcpServer,
  MEMORY_TTL_MS_PER_DAY,
  memoryArgsError,
  memoryFailureText,
  memoryJsonSchema,
  renamedMemoryParamError,
  formatMemoryHit,
} from "../dist/index.js";
import { memoryZodShape } from "../dist/tool-contract-zod.js";

const hit = { key: "k1", content: "one fact", score: 0.5 };

function backend(calls = []) {
  return {
    recall: async (_q, n) => { calls.push(["recall", n]); return [hit]; },
    get: async () => hit,
    recallByTag: async () => [],
    remember: async (input) => { calls.push(["remember", input]); },
    forget: async (key) => { calls.push(["forget", key]); },
  };
}

const tool = (tools, name) => {
  const found = tools.find((t) => t.name === name);
  assert.ok(found, `${name} registered`);
  return found;
};

/** Every name the contract renamed or this server cannot honour — none may be advertised as a property. */
const NEVER_ADVERTISED = ["topK", "k", "ttl_days", "text", "memoryId", "scope"];

/** Calls `name` through a real MCP client connected in memory to `server` (an McpServer instance). */
async function callThroughMcp(server, name, args) {
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
  await server.connect(serverSide);
  const client = new Client({ name: "tool-contract-test", version: "1" });
  await client.connect(clientSide);
  try {
    const { tools } = await client.listTools();
    const result = await client.callTool({ name, arguments: args });
    return { tools, result };
  } finally {
    await client.close();
  }
}

test("regression: memory_recall reads `limit` (it was topK)", async () => {
  const calls = [];
  const res = await tool(buildMemoryTools(backend(calls)), "memory_recall").handler({ query: "x", limit: 2 });
  assert.equal(res.isError, undefined);
  assert.deepEqual(calls[0], ["recall", 2]);
});

test("regression: memory_recall rejects topK and k, naming limit", async () => {
  const recall = tool(buildMemoryTools(backend()), "memory_recall");
  for (const old of ["topK", "k"]) {
    const res = await recall.handler({ query: "x", [old]: 3 });
    assert.equal(res.isError, true);
    assert.equal(res.content[0].text, `memory_recall failed: ${old} was renamed to limit in memory tool contract v2.`);
  }
});

test("regression: memory_remember rejects ttl_days with the millisecond conversion", async () => {
  const remember = tool(buildMemoryTools(backend()), "memory_remember");
  const res = await remember.handler({ key: "a", content: "b", ttl_days: 2 });
  assert.equal(res.isError, true);
  assert.equal(
    res.content[0].text,
    "memory_remember failed: ttl_days was renamed to ttlMs in memory tool contract v2 (it is now in milliseconds: multiply days by 86400000).",
  );
});

test("regression: memory_remember stores ttlMs as given and rejects scope it cannot honour", async () => {
  const calls = [];
  const remember = tool(buildMemoryTools(backend(calls)), "memory_remember");
  const ttlMs = 2 * MEMORY_TTL_MS_PER_DAY;
  const okRes = await remember.handler({ key: "a", content: "b", ttlMs });
  assert.equal(okRes.isError, undefined);
  assert.equal(calls[0][1].ttlMs, ttlMs);
  const scoped = await remember.handler({ key: "a", content: "b", scope: "tenant" });
  assert.equal(scoped.isError, true);
  assert.equal(scoped.content[0].text, "memory_remember failed: scope is not supported here: this memory server keeps one flat store; omit scope.");
});

test("regression: no renamed or unsupported parameter is advertised in any memory tool schema", () => {
  const tools = buildMemoryTools(backend());
  for (const name of ["memory_recall", "memory_remember", "memory_forget"]) {
    const shapeKeys = Object.keys(tool(tools, name).inputSchema);
    for (const old of NEVER_ADVERTISED) assert.ok(!shapeKeys.includes(old), `${name} must not advertise ${old}`);
  }
  assert.deepEqual(Object.keys(tool(tools, "memory_remember").inputSchema), ["key", "content", "tags", "importance", "ttlMs"]);
  const catalog = createMemoryMcpCatalog(backend());
  for (const entry of catalog.list()) {
    const properties = Object.keys(entry.inputSchema.properties ?? {});
    for (const old of NEVER_ADVERTISED) assert.ok(!properties.includes(old), `${entry.name} must not advertise ${old}`);
  }
});

test("regression: a removed parameter reaches a catalog caller as the contract's failure text, not a validation error", async () => {
  const catalog = createMemoryMcpCatalog(backend());
  const recall = catalog.resolve(catalog.list(), "memory_recall");
  const res = await catalog.callPrepared(recall, { query: "x", topK: 3 });
  assert.equal(res.isError, true);
  assert.equal(res.content[0].text, "memory_recall failed: topK was renamed to limit in memory tool contract v2.");
  const remember = catalog.resolve(catalog.list(), "memory_remember");
  const scoped = await catalog.callPrepared(remember, { key: "a", content: "b", scope: "tenant" });
  assert.match(scoped.content[0].text, /^memory_remember failed: scope is not supported here: /);
});

test("regression: registerTool (stdio/HTTP McpServer) passes a removed parameter to the handler and answers with the contract text", async () => {
  const { tools, result } = await callThroughMcp(buildMcpServer(backend()), "memory_recall", { query: "x", topK: 3 });
  assert.equal(result.isError, true);
  assert.equal(result.content[0].text, "memory_recall failed: topK was renamed to limit in memory tool contract v2.");
  const recall = tools.find((t) => t.name === "memory_recall");
  assert.ok(recall, "memory_recall listed");
  for (const old of NEVER_ADVERTISED) assert.ok(!(old in (recall.inputSchema.properties ?? {})), `memory_recall must not advertise ${old}`);
});

test("regression: the Agent SDK in-process server passes a removed parameter to the handler and answers with the contract text", async () => {
  const sdk = await createMemoryMcpServer(backend());
  const { tools, result } = await callThroughMcp(sdk.instance, "memory_remember", { key: "a", content: "b", ttl_days: 2 });
  assert.equal(result.isError, true);
  assert.equal(
    result.content[0].text,
    "memory_remember failed: ttl_days was renamed to ttlMs in memory tool contract v2 (it is now in milliseconds: multiply days by 86400000).",
  );
  const remember = tools.find((t) => t.name === "memory_remember");
  assert.ok(remember, "memory_remember listed");
  for (const old of NEVER_ADVERTISED) assert.ok(!(old in (remember.inputSchema.properties ?? {})), `memory_remember must not advertise ${old}`);
});

test("regression: every memory_* failure is isError with `<tool> failed: <message>` (an Error's message only)", async () => {
  const boom = async () => { throw new Error("backend down"); };
  const tools = buildMemoryTools({ recall: boom, get: boom, recallByTag: boom, remember: boom, forget: boom });
  for (const name of ["memory_recall", "memory_remember", "memory_forget"]) {
    const args = name === "memory_recall" ? { query: "q" } : name === "memory_remember" ? { key: "k", content: "c" } : { key: "k" };
    const res = await tool(tools, name).handler(args);
    assert.equal(res.isError, true);
    assert.equal(res.content.length, 1);
    assert.equal(res.content[0].text, `${name} failed: backend down`);
  }
});

test("regression: memory_get renders its hit through the contract's hit line, unclipped", async () => {
  const long = "x".repeat(2_000);
  const get = tool(buildMemoryTools({ ...backend(), get: async () => ({ key: "k1", content: long, score: 0.9, tags: ["t"] }) }), "memory_get");
  const res = await get.handler({ key: "k1" });
  assert.equal(res.content[0].text, formatMemoryHit({ key: "k1", content: long }, Number.POSITIVE_INFINITY));
  assert.equal(res.content[0].text, `• k1\n  ${long}`);
});

/** A zod field's description; an optional field keeps it on the schema it wraps. */
const describedAs = (field) => field.description ?? field.unwrap?.().description;

test("regression: memory_recall's limit description keeps the deployment cap", () => {
  const recall = tool(buildMemoryTools(backend(), { maxResults: 3 }), "memory_recall");
  assert.match(describedAs(recall.inputSchema.limit), /\(max 3\)$/);
});

test("regression: memoryZodShape keeps a caller's limit note when the cap is set, and omits unsupported parameters", () => {
  const recall = memoryZodShape("memory_recall", { limitMax: 4, notes: { limit: "Default 4." } });
  assert.match(describedAs(recall.limit), /\(max 4\) Default 4\.$/);
  const remember = memoryZodShape("memory_remember", { unsupported: { scope: "no scopes", tags: "no tags" } });
  assert.deepEqual(Object.keys(remember), ["key", "content", "importance", "ttlMs"]);
});

test("the contract helpers: names, schema and hit formatting", () => {
  assert.equal(renamedMemoryParamError("memory_recall", { limit: 1 }), null);
  assert.equal(renamedMemoryParamError("memory_forget", { topK: 1 }), null, "topK is only a memory_recall name");
  assert.equal(memoryArgsError("memory_remember", { scope: "agent" }, { scope: "no" }), "scope is not supported here: no");
  assert.equal(memoryFailureText("memory_forget", "x"), "memory_forget failed: x");
  const schema = memoryJsonSchema("memory_remember", { omit: ["scope"] });
  assert.deepEqual(schema.required, ["key", "content"]);
  assert.deepEqual(Object.keys(schema.properties), ["key", "content", "tags", "importance", "ttlMs"]);
  assert.equal(schema.properties.ttlMs.type, "integer");
  assert.equal(formatMemoryHit({ key: "k", content: "abcdef", tags: ["t"] }, 3), "• k tags=[t]\n  abc…");
});
