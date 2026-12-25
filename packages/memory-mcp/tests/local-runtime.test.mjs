// Tests for the pinned npx spec and the local server runtime installer.
// In-memory fs + fake `run`: nothing touches npm or a real machine.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
    buildServerSpec, installLocalRuntime, runtimeBinPath, defaultRuntimeDir,
    installMemoryServer, MCP_PACKAGE, RUNTIME_PEERS, MCP_BIN, MCP_BIN_RELATIVE,
} from "../dist/index.js";
import { readFileSync } from "node:fs";

test("the runtime bin path is the package's own published bin", () => {
    const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
    assert.equal(pkg.bin[MCP_BIN], MCP_BIN_RELATIVE);
    assert.ok(pkg.files.some((f) => MCP_BIN_RELATIVE.startsWith(f.replace(/\/$/, "") + "/")), "bin ships in `files`");
});

const N = (p) => p.replace(/\\/g, "/");

function memFs(seed = {}) {
    const files = new Map(Object.entries(seed).map(([k, v]) => [N(k), v]));
    const dirs = new Set();
    const dirname = (p) => N(p).replace(/\/[^/]*$/, "");
    const seedDirs = (p) => { let d = dirname(p); while (d && !dirs.has(d)) { dirs.add(d); d = dirname(d); } };
    for (const p of files.keys()) seedDirs(p);
    return {
        files,
        get: (p) => files.get(N(p)),
        existsSync: (p) => files.has(N(p)) || dirs.has(N(p)),
        readFileSync: (p) => files.get(N(p)),
        writeFileSync: (p, data) => { files.set(N(p), data); },
        mkdirSync: (p) => seedDirs(N(p) + "/_"),
        copyFileSync: (src, dest) => { files.set(N(dest), files.get(N(src))); },
    };
}

/** A fake npm that "installs" the bin into the fs when asked to succeed. */
function fakeRun(fs, dir, result = { status: 0, stdout: "", stderr: "" }, createBin = true) {
    const calls = [];
    const run = (command, args, options) => {
        calls.push({ command, args, options });
        if (result.status === 0 && createBin) fs.writeFileSync(runtimeBinPath(dir), "// bin");
        return result;
    };
    return { run, calls };
}

test("pinned spec: --prefer-offline, exact version, bin last; win32 wraps in cmd /c", () => {
    const linux = buildServerSpec({ platform: "linux", version: "1.2.3" });
    assert.equal(linux.command, "npx");
    assert.equal(linux.args[0], "--prefer-offline");
    assert.ok(linux.args.includes(`${MCP_PACKAGE}@1.2.3`));
    assert.equal(linux.args.at(-1), "builderforce-memory-mcp");

    const win = buildServerSpec({ platform: "win32", version: "1.2.3" });
    assert.equal(win.command, "cmd");
    assert.deepEqual(win.args.slice(0, 3), ["/c", "npx", "--prefer-offline"]);

    const unpinned = buildServerSpec({ platform: "linux" });
    assert.ok(!unpinned.args.includes("--prefer-offline"));
    assert.ok(unpinned.args.includes(MCP_PACKAGE));
});

test("installLocalRuntime: writes package.json once, runs npm on linux", () => {
    const dir = "/home/u/.builderforce-memory/server";
    const fs = memFs();
    const { run, calls } = fakeRun(fs, dir);
    const out = installLocalRuntime({ version: "1.2.3", dir, platform: "linux", fs, run });

    assert.equal(out.dir, dir);
    assert.equal(out.bin, runtimeBinPath(dir));
    assert.deepEqual(JSON.parse(fs.get(`${dir}/package.json`)), { name: "builderforce-memory-runtime", private: true });
    assert.equal(calls.length, 1);
    assert.equal(calls[0].command, "npm");
    assert.equal(calls[0].options.shell, false);
    assert.equal(calls[0].options.cwd, dir);
    assert.ok(calls[0].args.includes(`${MCP_PACKAGE}@1.2.3`));
    for (const peer of RUNTIME_PEERS) assert.ok(calls[0].args.includes(peer), peer);

    // An existing package.json is not overwritten.
    fs.writeFileSync(`${dir}/package.json`, "KEEP");
    installLocalRuntime({ version: "1.2.3", dir, platform: "linux", fs, run });
    assert.equal(fs.get(`${dir}/package.json`), "KEEP");
});

test("installLocalRuntime: win32 uses npm.cmd through a shell", () => {
    const dir = "C:/Users/u/.builderforce-memory/server";
    const fs = memFs();
    const { run, calls } = fakeRun(fs, dir);
    installLocalRuntime({ version: "1.2.3", dir, platform: "win32", fs, run });
    assert.equal(calls[0].command, "npm.cmd");
    assert.equal(calls[0].options.shell, true);
});

test("installLocalRuntime: non-zero status throws with status and stderr tail", () => {
    const dir = "/r";
    const fs = memFs();
    const stderr = Array.from({ length: 30 }, (_, i) => `line${i}`).join("\n");
    const { run } = fakeRun(fs, dir, { status: 7, stdout: "", stderr });
    assert.throws(
        () => installLocalRuntime({ version: "1.2.3", dir, platform: "linux", fs, run }),
        (err) => /7/.test(err.message) && err.message.includes("line29") && !err.message.includes("line0\n"),
    );
});

test("installLocalRuntime: throws when the bin is missing after a zero exit", () => {
    const dir = "/r";
    const fs = memFs();
    const { run } = fakeRun(fs, dir, { status: 0, stdout: "", stderr: "" }, false);
    assert.throws(
        () => installLocalRuntime({ version: "1.2.3", dir, platform: "linux", fs, run }),
        /bin is missing/,
    );
});

test("installMemoryServer forwards version into the pinned spec", () => {
    const fs = memFs();
    const results = installMemoryServer({
        hosts: ["cursor"],
        version: "1.2.3",
        fs,
        hostEnv: { homedir: "/home/u", platform: "linux", env: {} },
    });
    assert.equal(results[0].status, "installed", JSON.stringify(results));
    const entry = JSON.parse(fs.get("/home/u/.cursor/mcp.json")).mcpServers["builderforce-memory"];
    assert.equal(entry.args[0], "--prefer-offline");
    assert.ok(entry.args.includes(`${MCP_PACKAGE}@1.2.3`));
});

test("defaultRuntimeDir sits beside the canonical store", () => {
    assert.equal(N(defaultRuntimeDir("/home/u")), "/home/u/.builderforce-memory/server");
});

test("regression: the installed launch never queries the registry at startup", () => {
    const local = buildServerSpec({ localBin: runtimeBinPath("/x") });
    assert.equal(local.command, "node");
    assert.deepEqual(local.args, [runtimeBinPath("/x")]);
    assert.ok(!local.args.includes("npx"));

    for (const platform of ["linux", "win32"]) {
        const { args } = buildServerSpec({ platform, version: "2026.1.2" });
        assert.ok(args.includes("--prefer-offline"), platform);
        assert.ok(args.includes(`${MCP_PACKAGE}@2026.1.2`), platform);
    }
});
