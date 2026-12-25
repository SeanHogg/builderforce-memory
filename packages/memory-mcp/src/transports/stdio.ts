/**
 * stdio transport — the portable path. Any MCP client in any language launches
 * this as a subprocess and speaks MCP over stdin/stdout. Consumed from the
 * Claude Agent SDK as:
 *   mcpServers: {
 *     builderforce_memory: { type: "stdio", command: "npx",
 *                            args: ["--prefer-offline", "-y", "@seanhogg/builderforce-memory-mcp@<version>"] }
 *   }
 */

import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import type { MemoryBackend } from "../backend.js";
import { createMemoryTransportServer, type McpServerOptions } from "./mcp-server.js";

/** Serves `backend` over stdio. Resolves when the transport closes. */
export async function runStdio(backend: MemoryBackend, opts: McpServerOptions = {}): Promise<void> {
    const server = createMemoryTransportServer(backend, opts);
    await server.connect(new StdioServerTransport());
}
