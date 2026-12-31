import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const read = path => readFileSync(new URL(path, import.meta.url), "utf8");
const json = path => JSON.parse(read(path));

test("regression: the MCP installer, registry and runtime ship the same release", () => {
    const mcp = json("../package.json");
    const memory = json("../../memory/package.json");
    const engine = json("../../memory-engine/package.json");
    const server = json("../server.json");
    const plugin = json("../../../plugins/builderforce-memory/.claude-plugin/plugin.json");
    assert.equal(memory.version, mcp.version);
    assert.equal(server.version, mcp.version);
    assert.equal(server.packages.find(item => item.identifier === mcp.name)?.version, mcp.version);
    assert.equal(plugin.version, mcp.version);
    assert.ok(plugin.mcpServers["builderforce-memory"].args.includes(`${mcp.name}@${mcp.version}`));
    assert.equal(mcp.dependencies[memory.name], "workspace:^");
    assert.equal(memory.peerDependencies[engine.name], "workspace:^");
});
