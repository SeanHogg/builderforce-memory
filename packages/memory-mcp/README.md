# @seanhogg/builderforce-memory-mcp

Give any MCP client a persistent memory. Install it into every supported agent on this machine:

```bash
npx -y -p @seanhogg/builderforce-memory-mcp builderforce-memory-install
```

Supported hosts: Claude Code, Claude Desktop, Cursor, Windsurf, VS Code, Cline, Gemini CLI and
Codex CLI. They share one store. Options are in
[One-shot install](#one-shot-install-into-any-mcp-host-not-just-claude).

**Tools:** recall, get, recall by tag, remember, forget, compact and restore. With a workspace key,
token usage and model efficiency. Opt-in, recorded demonstrations and procedures. See
[the tool contract](#the-tool-contract-v2) and [Experience](#experience--what-builderforce-has-done-opt-in).

| Entry point | What it is |
|---|---|
| `@seanhogg/builderforce-memory-mcp` | The server, transports, local backend and installer, for use from code |
| `…/compaction` | The compaction rules, with no dependencies. See [Compaction rules](#compaction-rules-seanhoggbuilderforce-memory-mcpcompaction) |
| `…/experience` | The host and tools for demonstrations, procedures and runs |
| `builderforce-memory-mcp` | Command: the stdio server |
| `builderforce-memory-mcp-http` | Command: the HTTP server |
| `builderforce-memory-install` | Command: the installer |

It exposes [`@seanhogg/builderforce-memory`](../memory) through one tool core over a pluggable
`MemoryBackend`, with three transports:

| Transport | Factory | Consumed as | Use when |
|---|---|---|---|
| **In-process (Claude Agent SDK)** | `createMemoryMcpServer(backend)` | the returned `type:"sdk"` object | the consuming product is TS and runs `@anthropic-ai/claude-agent-sdk` in-process — lowest latency |
| **stdio** | `runStdio(backend)` / `npx @seanhogg/builderforce-memory-mcp` | `{ type:"stdio", command, args }` | any language / separate process; decouples the SSM+IndexedDB deps from the consumer |
| **HTTP (Streamable)** | `createMemoryHttpHandler(backend, { authToken })` | `{ type:"http", url, headers }` | multi-tenant / networked (builderforce.ai hosting, remote agents) |

### Shared Builderforce MCP runtime

Memory installs `@seanhogg/builderforce-mcp` automatically. The stdio and HTTP servers advertise names like `memory__recall` and accept existing calls to `memory_recall`. Both use the shared output policy. The Agent SDK transport also applies that policy and retains its tool names for existing allow-lists. The installer CLI and programmatic installer use the shared config codec to preserve comments in JSONC host files.

## Where this fits
Part of BuilderForce's **Idea → Make → Run → Measure → Reach** method ([definitions](https://github.com/SeanHogg/Builderforce.ai/blob/main/docs/specs/README.md)). This package serves **Make**: exposes BuilderForce Memory to any MCP client so agents recall instead of re-reading.

> **Technical report & peer review.** This transport is reviewed in the BuilderForce Models technical report's adversarial [`PEER-REVIEW.md`](../../publication/evermind/PEER-REVIEW.md). Since v2026.6.34 the HTTP handler compares tokens in constant time and isolates tenants: a bearer token selects that tenant's own backend (`tenants` map or `resolveBackend`), an unknown token is rejected, and an optional rate limit applies per tenant. See the resolution addendum in `PEER-REVIEW.md` (tracked as `EVM-3`).

## Why this saves tokens

The point of an external memory store is **fetch-on-demand** instead of pinning
your whole memory file into every prompt. That only pays off if recall is
*selective*, so the caps are enforced server-side in [`tools.ts`](src/tools.ts):

- `memory_recall` returns a **ranked top-K** (default 5, hard-capped), never the store.
- Each entry's content is **truncated** (default 500 chars) before it hits context.
- There is **no "return everything" tool** — a dump-all is more expensive than inlining.
- `memory_compact` shrinks a fact the local model has already ABSORBED down to a
  one-line pointer stub, so it stops filling context. It is **lossless**: a recall probe
  must pass first, and the original is archived (recall still returns it) — see below.
  It writes **through the live store**, which keeps memory and the on-disk snapshot in
  agreement.
- Recall ranks by hybrid fusion (BM25 ⊕ optional CPU SSM embedding) and then
  weights by importance (×(0.5+importance)). Old facts are not ranked down;
  `ranking: { recencyHalfLifeDays: 90 }` halves a fact's score every 90 days.
  Keyword matching ignores function words and joins English word forms, and a period in the query ("last week",
  "in March 2024", English only) favours facts written in it.
  Save conversation turns as `Ann: ...`: a reply is then also found through the message
  beside it, and turns by a person the query names rank higher. If your users mix people
  up, pass `ranking: { speakerBoost: 1 }`.
  `createLocalMemoryStoreBackend({ ranking: false })` turns all of these off, and
  `ranking: { contentTerms: false, stemTerms: false, contextWeight: 0, speakerBoost: 1,
  timeAware: false, recencyHalfLifeDays: 90 }` restores
  the ranking of 2026.10.116.
  Overwrite a fact under its own key when it changes: an outdated copy under another
  key ranks level with the new one. The defaults come from the
  [measured results](../../docs/memory-benchmarks.md#measured-results).

Tool descriptions are prescriptive ("call this *before* answering when…") because
recent Claude models reach for tools more conservatively; the trigger condition in
the description is what drives should-call rate. Pair this with prompt caching (keep
the tool set identical across tenants so the cached prefix survives) and context
editing (prune stale recalled facts) for the full win.

## Performance

Startup of the local backend, by number of stored facts. Measured 2026-12-29 on an Intel Core Ultra 7 165H, Windows 11, Node 26.13.1.

| Facts | Ready | First lookup | Heap after GC | RSS |
|---:|---:|---:|---:|---:|
| 0 | 53 ms (52–55) | 2.9 ms | 6.21 MiB | 60.9 MiB |
| 500 | 78 ms (75–86) | 0.5 ms | 7.39 MiB | 66.0 MiB |
| 1,000 | 101 ms (88–113) | 0.6 ms | 8.27 MiB | 70.6 MiB |

Each figure is the median of five passes, and each pass is the median of five fresh
processes. Brackets show the range. A busy machine can take two to three times as long.
Semantic recall was off, and an embedder adds time. To reproduce, run `pnpm build` and
`pnpm bench:startup` in the repository. Full results are in the
[performance review](../../docs/performance-review.md#current-results-2026-12-29).

## The tool contract (v2)

`memory_recall`, `memory_remember` and `memory_forget` are defined ONCE, in
[`packages/memory/src/tool-contract`](../memory/src/tool-contract/index.ts) (published as
`@seanhogg/builderforce-memory/tool-contract`, no dependencies, re-exported from this package). This server, the Builderforce agent-tools registry and the `memory-lancedb` plugin all
build their schemas from it, so the three never drift.

| Tool | Parameters (camelCase) |
| --- | --- |
| `memory_recall` | `query` (required), `limit` |
| `memory_remember` | `key`, `content` (required), `tags`, `importance`, `ttlMs` (milliseconds, at most 365 days), `scope` |
| `memory_forget` | `key` (required) |

The server also registers these memory tools (not part of the shared contract):

| Tool | Parameters | Notes |
| --- | --- | --- |
| `memory_get` | `key` (required) | Fetch one memory by its exact key. |
| `memory_recall_by_tag` | `tag` (required), `limit` | List memories carrying a tag. |
| `memory_history` | `key` (required), `at` | Past versions of a memory, newest first, or only what it said at the ISO time `at`. |
| `memory_compact` | `keys` (required), `stub`, `version`, `maxChars` | Write tool. Losslessly stub memories the local model already answers; see "Compaction rules" below. |
| `memory_restore` | `json`, `file` (stdio bin only) | Write tool. Restore the text of `(content lost)` stubs from an export. |

`memory_compact` and `memory_restore` are only registered on a writable backend, and `memory_history` only on a backend that has `history`.

The local backend keeps the last five versions of each memory, in the snapshot file too
(`createLocalMemoryStoreBackend({ historyLimit })`; 0 keeps none). Overwriting a memory therefore
does not erase what it said. To remove a secret, call `memory_forget`, which deletes the versions
as well; the `.bak` files and the compaction archive are separate and may still hold it.

**Gateway tools (only when `BUILDERFORCE_API_KEY` is set):** `token_usage` (today's token spend and budget for the workspace) and `model_efficiency` (which models performed best/cheapest for the workspace's recent work). Both take no parameters and read from `BUILDERFORCE_GATEWAY_URL`.

- **`scope` is not supported here** (this server keeps one flat store): it is not advertised, and a call that sends it fails with a message saying so rather than being ignored.
- **Failures** are MCP errors: `isError: true` with one text block, `<tool> failed: <message>` (an `Error` contributes its message only).
- **Breaking in v2:** `topK` and `k` became `limit`; `ttl_days` became `ttlMs` (milliseconds, multiply days by 86400000); memory-lancedb's `text` / `memoryId` became `content` / `key`. The old names are never advertised; the input schemas are loose objects, so a call that sends one reaches the handler and fails with an error naming the replacement. See [CHANGELOG.md](CHANGELOG.md).

## The seam

Everything is written against [`MemoryBackend`](src/backend.ts):

```ts
interface MemoryBackend {
  recall(query: string, topK: number): Promise<RecallHit[]>;  // semantic
  get(key: string): Promise<RecallHit | undefined>;           // exact
  recallByTag(tag: string, limit: number): Promise<RecallHit[]>;
  history?(key: string): Promise<MemoryVersion[]>;            // optional → enables memory_history
  remember?(input: RememberInput): Promise<void>;             // optional → read-only backends omit
  forget?(key: string): Promise<void>;
}
```

Ship the local `MemoryStoreBackend` (IndexedDB via `@seanhogg/builderforce-memory`) today;
drop in a networked builderforce.ai adapter later with **zero** changes to tools
or transports.

## Quick start — in-process with the Claude Agent SDK

```ts
import { query } from "@anthropic-ai/claude-agent-sdk";
import { createMemoryMcpServer, createLocalMemoryStoreBackend } from "@seanhogg/builderforce-memory-mcp";

const backend = await createLocalMemoryStoreBackend();          // IndexedDB (fake-indexeddb in Node)
const memory  = await createMemoryMcpServer(backend);           // type:"sdk" config

for await (const msg of query({
  prompt: "What language does this user prefer? Check memory first.",
  options: {
    mcpServers: { builderforce_memory: memory },
    allowedTools: ["mcp__builderforce_memory__*"],             // auto-approve, no prompts
  },
})) {
  if (msg.type === "result" && msg.subtype === "success") console.log(msg.result);
}
```

### The snapshot is shared — the server watches it

With `persistFile` set, the store lives in memory and the JSON snapshot is the source of
truth across process lifetimes. Other processes edit that file too (the BuilderForce VS
Code extension rewrites absorbed entries to stubs in place), so before every operation the
backend stats the file and **re-hydrates from disk when it changed underneath** — otherwise
this server, still holding the pre-edit bodies, would re-snapshot over that work on its next
write. Its own writes are stamped (mtime + size + content hash) the moment they land, so the
steady-state cost is one `stat` and there is no write-loop.

### SSM-embedding recall — including on a headless host (no GPU)

With no model configured the local backend ranks recall **lexically** (BM25). Point it
at a BuilderForce model checkpoint and the ordering becomes the SSM embedding's cosine ranking
**fused with** the lexical one (Reciprocal Rank Fusion — dense ⊕ sparse, so exact
tokens like identifiers and error codes are still caught). Every `memory_recall`
result names the ranker it used, so a degrade to lexical is never silent:

```
Ranked by: semantic recall (SSM embedding fused with lexical).
Ranked by: lexical recall (fallback - no embedding model loaded).
```

**The stdio/HTTP servers do not need a GPU for this.** `EvermindLM` is a pure-CPU
model and `EvermindLM.embed()` mean-pools + L2-normalises the same hidden state the
GPU `HybridMambaModel.embed()` does, to the same contract. Configure it with:

| Env | Meaning |
|-----|---------|
| `BUILDERFORCE_MEMORY_MODEL` | Path to a `.evermind` package holding an `evermind-lm`. |
| `BUILDERFORCE_MEMORY_TOKENIZER` | Tokenizer JSON for that checkpoint. Default `<model>.tokenizer.json`. |
| `BUILDERFORCE_MEMORY_VECTORS` | Vector-cache path. Defaults beside the memory snapshot. |

Vectors are cached **across process lifetimes** (stamped with the model's
fingerprint, so an adapted checkpoint invalidates them), because a per-session
subprocess that re-embedded the whole store on its first recall would cost more than
the lexical ranking it replaces.

In-process hosts pass an embedder directly — reuse an already-loaded GPU BuilderForce model
runtime rather than standing up a second model:

```ts
const backend = await createLocalMemoryStoreBackend({ runtime: ssmMemoryService.runtime });
```

Either way, recall quality improves automatically as that model is adapted/distilled.

## Experience — what BuilderForce has done (opt-in)

Facts are one kind of learned item; **experience** is another. An *episode* is a
recorded demonstration (a program and the UI steps a person took in it), a *procedure* is
what Train Once compiles from one (typed values become parameters, secrets never stored,
irreversible clicks gated for approval), and a *run* is one execution with its audit
trail. The domain lives in `@seanhogg/builderforce-memory-engine`; this server keeps it
durable and exposes it.

Set `BUILDERFORCE_MEMORY_EXPERIENCE=1` to register the tools (BuilderForce Desktop does). Off by
default, so ordinary coding-agent installs never carry them in their tool list.

| Tools | |
|---|---|
| `experience_info` | Snapshot file, screenshot folder, model path, counts. |
| `experience_overview` | Counts per brain region and recent activity, for drawing the brain (`days`, 1–365, optional). Includes the model version. |
| `experience_forget_all` | Delete every episode, screenshot, procedure and run (`confirm: true`). Memories and the model are untouched. |
| `episode_save` / `_list` / `_get` / `_forget` | Demonstrations. Screenshots go in `episodes/<id>/` and are deleted with the episode. |
| `skill_preview` / `_compile` / `_list` / `_get` / `_forget` / `_schedule`, `skills_due` | Train Once procedures and schedules. The shared server advertises these under `memory__procedure_*` and `memory__procedures_due`. Existing names remain valid for saved calls. |
| `run_start` / `_step` / `_finish` / `_list` / `_get` | Runs and their audit trail (newest 500 kept). |
| `experience_train` | Adapt the private model (`BUILDERFORCE_MEMORY_MODEL`) on every procedure it has not learned, through the engine's one adaptation recipe. The previous model is kept as `<model>.prev`. Opt-in `curate: true` first leaves out procedures whose runs mostly fail and near-copies (of each other, or of the 200 most recently learned), listing each one dropped; it is reconsidered next time. |

Stored beside the memory snapshot as `experience.json` (shared across processes exactly
like `memory.json`) plus `episodes/`. Never served to a token-selected tenant of the
HTTP handler.

## One-shot install into any MCP host (not just Claude)

```bash
# Auto-detect installed agents and register the memory server into each:
npx -y -p @seanhogg/builderforce-memory-mcp builderforce-memory-install

npx -y -p @seanhogg/builderforce-memory-mcp builderforce-memory-install --host=all
npx -y -p @seanhogg/builderforce-memory-mcp builderforce-memory-install --host=cursor,windsurf
```

Writes the stdio server entry into each host's own config, idempotently and with
`.bak` backups. Supported hosts: **Claude Code, Claude Desktop, Cursor, Windsurf,
VS Code, Cline, Gemini CLI, Codex CLI**. Every agent points at one shared store
at `~/.builderforce-memory/memory.json`. First use imports a legacy snapshot and
its archive from `~/.claude/builderforce-memory/` when the canonical snapshot is
absent. It also imports legacy experience and episode screenshots when the
canonical experience snapshot is absent. When both fact snapshots exist,
the canonical snapshot is used and the legacy copy
remains available for recovery. Re-run the installer to update old host entries
and Claude hooks that pinned the legacy path. Use `--memory-file` or
`BUILDERFORCE_MEMORY_FILE` for an explicit store. `--readonly` drops the write
tools. `--local=<dist/bin/stdio.js>` runs a checkout for development.

By default the installer also installs the server into `~/.builderforce-memory/server`
and registers `node <that>/dist/bin/stdio.js` — no `npx`, so no npm registry lookup
when the host starts the server (a slow lookup could exceed the host's MCP connect
timeout). Re-running the installer updates that runtime. `--runtime-dir=<path>` moves
it; `--npx` skips it and registers the version-pinned `npx --prefer-offline` launch.

The same launch spec is exported for programmatic use:
`buildServerSpec()` / `installMemoryServer()` (see `src/install/`).

### Claude Code: the self-driving "memory combo"

Registering the server gives Claude Code the memory *tools*. For Claude Code the
installer ALSO wires hooks so memory is **self-driving instead of advisory** (skip
with `--no-hooks`):

| Hook | Behaviour |
|------|-----------|
| `SessionStart` | Inject a digest of the top durable memories. |
| `PreCompact` | Flush durable learnings before the window is summarised. |
| `UserPromptSubmit` | **Contextual recall** — score memories against the prompt and inject the relevant ones, so a stored fact is retrieved at the *decision point*, not only at session start. |
| `Stop` | **Autonomous capture** — if the user's last message was a durable instruction/correction and it wasn't consolidated this turn, BLOCK the stop with a directive to `memory_remember`. Capture flows through the MCP write path (never racing the snapshot); a `stop_hook_active` guard means at most one nudge per turn. |

All four point at one generated, dependency-free hook script
(`~/.claude/builderforce-memory/bfmem-hook.mjs`, four modes) plus a companion
skill. Idempotent + `.bak`-safe. Source of truth: `src/install/claude-hooks.ts`
(`installClaudeCombo` / `bfmemHookSource`).

## Quick start — stdio (any process / language)

```bash
npx -y @seanhogg/builderforce-memory-mcp        # serves the local MemoryStore over stdio
```

```ts
mcpServers: {
  builderforce_memory: { type: "stdio", command: "npx", args: ["--prefer-offline", "-y", "@seanhogg/builderforce-memory-mcp@<version>"] },
}
```

Env: `BUILDERFORCE_MEMORY_DB` (db name), `BUILDERFORCE_MEMORY_READONLY=1` (drop write tools),
`BUILDERFORCE_API_KEY` (`bfk_*` tenant key; when set, exposes the gateway cost tools),
`BUILDERFORCE_GATEWAY_URL` (gateway base URL, default `https://api.builderforce.ai`).

## Quick start — HTTP (multi-tenant)

```bash
BUILDERFORCE_MEMORY_TOKEN=secret PORT=8787 npx @seanhogg/builderforce-memory-mcp-http
```

```ts
mcpServers: {
  builderforce_memory: {
    type: "http",
    url: "http://localhost:8787",
    headers: { Authorization: "Bearer secret" },
  },
}
```

Or mount `createMemoryHttpHandler(backend, { authToken })` on your own Node/Express
server against any backend (including a future remote one).

Set `BUILDERFORCE_MEMORY_TOKEN_FILE` to read the owner token from a secret file.
Replace the file to rotate the credential. An empty or unavailable file denies
requests until the credential is restored.

## Custom / remote backend

Implement `MemoryBackend` and hand it to any transport:

```ts
import { createMemoryMcpServer, type MemoryBackend } from "@seanhogg/builderforce-memory-mcp";

const remote: MemoryBackend = {
  recall:      (q, k)   => bfClient.search(q, k),
  get:         (key)    => bfClient.get(key),
  recallByTag: (t, lim) => bfClient.byTag(t, lim),
  remember:    (input)  => bfClient.put(input),
  forget:      (key)    => bfClient.delete(key),
};
const server = await createMemoryMcpServer(remote);
```

## Compaction rules (`@seanhogg/builderforce-memory-mcp/compaction`)

The stub format that `memory_compact` writes (`[absorbed→Evermind vN] <first line>`) is published as a dependency-free subpath. An external compactor imports its rules from it, so its stubs are byte-identical to the server's and neither re-stubs the other.

**Lossless contract** (what every compactor must do, in order):

1. `planLosslessCompaction(candidates, { probe, version })` — the structural rules (`planCompaction`: skip stubs, never grow an entry) **plus a recall probe**: `probeQuestionFor(key, content)` blanks the fact's most identifying token and the local model must supply it (`probePasses`). No probe, or a wrong answer, leaves the fact uncompacted (`no_probe` / `probe_failed`).
2. Archive every write's `archive` row (`mergeArchive` into `defaultArchiveFile(memoryFile)` → `memory.archive.json`) — durably, **before** any stub is written. The archive sits outside the snapshot, is only merged into and never pruned, so it survives snapshot rewrites, `forget`, and the 10,000-entry cap.
3. Write the stubs.

Reads resolve a stub to its archived original (`RecallHit.content` = full text, `RecallHit.stub` = the stored stub). A stub with **no** archive is `contentLost`: tools and the Claude Code hooks label it `CONTENT_LOST_LABEL` — *"(content lost — re-verify before relying on it)"* — and the hooks importance-demote it. `memory_restore` (`file` on the stdio bin, inline `json` everywhere) brings the text back from `[{key, content}]` or the BuilderForce model coordinator's `[{id, text}]` `mem:` dump: matched by key (an `id` loses its `mem:` prefix), else uniquely by first line against the stub's pointer; the text is archived beside the stub, so the token saving stays.

Every overwrite of a shared store file (`SharedJsonFile`: the snapshot, the archive, `experience.json`) first rotates the previous version into `<file>.bak.1` … `.bak.3`.

## Dependencies

`@modelcontextprotocol/sdk`, `zod`, `@seanhogg/builderforce-memory` and
`@seanhogg/builderforce-mcp` are hard dependencies. `@anthropic-ai/claude-agent-sdk`
(SDK transport), `@seanhogg/builderforce-memory-engine` and `fake-indexeddb` (local
backend) are **optional peers**, imported indirectly — install only what your
transport/backend needs.

## License

MIT © 2026 Sean Hogg. You may use, change and sell this code.

- **If you use the code, attribution is required.** Any copy, or substantial part of it, must keep the copyright notice and permission notice in [LICENSE](./LICENSE).
- **If you read it and build on its ideas, please credit it** with a link to this project.

[NOTICE.md](./NOTICE.md) has the wording to paste, and credits the work by others that we use.
