#!/usr/bin/env node
/**
 * `builderforce-memory-mcp-http` — Streamable HTTP MCP server over the LOCAL
 * MemoryStore. A reference host; in production builderforce.ai would mount
 * createMemoryHttpHandler() against a shared/remote backend instead.
 *
 * Env:
 *   PORT                          Listen port (default 8787).
 *   BUILDERFORCE_MEMORY_TOKEN     Bearer token required on every request (recommended).
 *   BUILDERFORCE_MEMORY_TOKEN_FILE  Read the current bearer token from this file on every request.
 *   BUILDERFORCE_MEMORY_DB        IndexedDB database name.
 *   BUILDERFORCE_MEMORY_READONLY  '1' to disable remember/forget tools.
 *   BUILDERFORCE_MEMORY_FILE      JSON snapshot path (also sites the vector cache).
 *   BUILDERFORCE_MEMORY_MODEL     `.evermind` package to rank recall by SSM embedding
 *                                 (pure CPU, no GPU). Unset = lexical ranking.
 *   BUILDERFORCE_MEMORY_TOKENIZER Tokenizer JSON for that checkpoint.
 *   BUILDERFORCE_MEMORY_VECTORS   Persistent vector-cache path.
 *   BUILDERFORCE_GATEWAY_URL      Gateway base URL (default https://api.builderforce.ai).
 *   BUILDERFORCE_API_KEY          `bfk_*` tenant key. When set, exposes the cost tools.
 *   BUILDERFORCE_MEMORY_EXPERIENCE '1' to expose the experience tools.
 */

import { readFile } from "node:fs/promises";
import http from "node:http";
import { createLocalMemoryStoreBackend } from "../backends/memory-store.js";
import { createRecallEmbedder } from "../embedding/index.js";
import { createExperienceHost } from "../experience/host.js";
import { resolveMemoryFileAsync } from "../install/server-spec.js";
import { lazyRecallProbe } from "../model/recall-probe.js";
import { createMemoryHttpHandler } from "../transports/http.js";

const memoryFile = await resolveMemoryFileAsync(process.env, undefined, {
    log: (line) => void process.stderr.write(`${line}\n`),
});

const backend = await createLocalMemoryStoreBackend({
    dbName: process.env["BUILDERFORCE_MEMORY_DB"],
    // Durable like the stdio bin — without it every restart of this server lost the
    // store even though BUILDERFORCE_MEMORY_FILE was documented as its snapshot.
    persistFile: memoryFile,
    // Same embedder decision as the stdio bin, from the same helper — the two
    // servers must not rank recall differently.
    runtime: (await createRecallEmbedder({ memoryFile })) ?? undefined,
});

const tokenFile = process.env["BUILDERFORCE_MEMORY_TOKEN_FILE"]?.trim();
const authToken = tokenFile
    ? async () => (await readFile(tokenFile, "utf8")).trim() || undefined
    : process.env["BUILDERFORCE_MEMORY_TOKEN"];
const handler = createMemoryHttpHandler(backend, {
    authToken,
    writable: process.env["BUILDERFORCE_MEMORY_READONLY"] !== "1",
    // Optional gateway-backed cost tools (token_usage, model_efficiency). Only
    // exposed when an API key is present; URL defaults to the public gateway.
    gatewayUrl: process.env["BUILDERFORCE_GATEWAY_URL"] ?? "https://api.builderforce.ai",
    gatewayApiKey: process.env["BUILDERFORCE_API_KEY"],
    experience: await createExperienceHost({ memoryFile }),
    recallProbe: lazyRecallProbe(),
    // No readRestoreFile: a networked server never reads a caller-named path —
    // memory_restore takes the export inline.
});

if (process.env["BUILDERFORCE_MEMORY_EXPERIENCE"] === "1" && !authToken) {
    process.stderr.write(
        "[builderforce-memory-mcp-http] experience tools require BUILDERFORCE_MEMORY_TOKEN or BUILDERFORCE_MEMORY_TOKEN_FILE\n",
    );
}

const port = Number(process.env["PORT"] ?? 8787);

http.createServer((req, res) => {
    void handler(req, res).catch((err) => {
        if (!res.headersSent) res.writeHead(500, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: String(err) }));
    });
}).listen(port, "127.0.0.1", () => {
    process.stderr.write(`[builderforce-memory-mcp-http] listening on 127.0.0.1:${port}\n`);
});
