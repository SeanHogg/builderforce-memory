# Changelog — @seanhogg/builderforce-memory-mcp

## 2026.10.118

- **Recall ranks differently by default.** Keyword matching also joins English word forms ("moved", "moving"), and for conversation turns saved as `Ann: ...` recall finds a reply through the message beside it and favours the person the query names. On LoCoMo, recall@5 rose from 0.528 to 0.544. For the 2026.10.117 ranking, pass `ranking: { stemTerms: false, contextWeight: 0, speakerBoost: 1 }`.
- **Check this if your users mix people up:** a question that names the wrong person now often misses the right message. Pass `ranking: { speakerBoost: 1 }` to turn that signal off.

## 2026.10.117

- **Recall ranks differently by default.** Old facts are no longer ranked down (`recencyHalfLifeDays` is 0, was 90), keyword matching ignores function words ("what", "the"), and a period in the query ("last week", "in March 2024") favours facts written in it. On LoCoMo, recall@5 rose from 0.106 to 0.528; on LongMemEval, from 0.829 to 0.926. A query made only of function words now finds nothing by keyword.
- **Check this if your facts go stale:** an outdated fact saved under a different key now ranks level with the new one. Overwriting a key still replaces the fact. To bring the decay back, pass `ranking: { recencyHalfLifeDays: 90 }`. For the whole earlier ranking, pass `ranking: { contentTerms: false, timeAware: false, recencyHalfLifeDays: 90 }`.
- New read-only tool `memory_history`: the past versions of a memory, or what it said at a given time.
- The local backend keeps the last five versions of each memory, also in `memory.json` (`historyLimit`; 0 keeps none). Overwriting a memory no longer erases its old text from that file: use `memory_forget` to remove a secret. Compaction adds no version.
- `ranking.entityWeight` links facts by shared names. It is off: it lowered recall on LongMemEval.

## 2026.10.116

- Load and save embedding caches asynchronously.

## 2026.10.115

- Use asynchronous file operations in server workflows while preserving synchronous host APIs.

## 2026.10.114

- Uses memory 2026.10.113 for knowledge search during index updates. Bonsai remains the default embedding model.

## 2026.10.106 — BREAKING

### BREAKING — one memory tool contract everywhere (MEM-G117)

`memory_recall`, `memory_remember` and `memory_forget` now take the same camelCase parameters on every memory implementation (this server, the Builderforce agent-tools registry, the VS Code extension, the `memory-lancedb` plugin). There are no transition aliases: a call that sends an old name FAILS with an error naming the replacement. Change these values in your prompts, skills, CLAUDE.md lines, hooks, saved tool calls and allow-lists:

| Tool | Before (2026.10.105) | After (2026.10.106) | What to change |
| --- | --- | --- | --- |
| `memory_recall` | `{"query": "q", "topK": 3}` | `{"query": "q", "limit": 3}` | rename `topK` → `limit`; same count, still capped by `maxResults` |
| `memory_recall` | `{"query": "q", "k": 3}` (old SKILL.md) | `{"query": "q", "limit": 3}` | rename `k` → `limit` |
| `memory_remember` | `ttlMs` any positive integer | `ttlMs` 1 … `31536000000` (365 days) | a larger `ttlMs` now fails validation; send at most `31536000000` |
| `memory_remember` | `ttl_days: 7` (agent-tools callers) | `ttlMs: 604800000` | `ttlMs = ttl_days × 86400000` |
| `memory_remember` | `text` (memory-lancedb callers) | `content` | rename |
| `memory_remember` | `scope` silently dropped | `scope` rejected | omit `scope`: this server keeps one flat store |

What a caller now gets back for an old name (every transport: stdio, HTTP, in-process Agent SDK, the shared catalog):

- Before: `topK` / `k` / `scope` were stripped by the schema and the call succeeded with the defaults.
- After: `isError: true`, one text block, e.g. `memory_recall failed: topK was renamed to limit in memory tool contract v2.`, `memory_remember failed: ttl_days was renamed to ttlMs in memory tool contract v2 (it is now in milliseconds: multiply days by 86400000).`, `memory_remember failed: scope is not supported here: this memory server keeps one flat store; omit scope.`

Failure text (exact before → after):

| Case | Before | After |
| --- | --- | --- |
| a backend throws in `memory_recall` | `recall failed: Error: <message>` | `memory_recall failed: <message>` |
| … in `memory_remember` / `memory_forget` / `memory_get` / `memory_recall_by_tag` | `remember failed: Error: <message>` (etc.) | `memory_remember failed: <message>` (etc.) |
| a missing argument | `query is required.` | `memory_recall failed: query is required.` (likewise `key`, `content`, `tag`) |
| a throw in `memory_compact` / `memory_restore` / `token_usage` / `model_efficiency` / `experience_*` | `compact failed: Error: <message>` | `compact failed: <message>` (the `Error: ` prefix is gone) |

Every failure is `isError: true`. Success text on this server is the same as in 2026.10.105: `Remembered "<key>".`, `Forgot "<key>".`, and `• <key> score=0.850 tags=[…]` + indented content per recalled memory (now rendered by the shared `formatMemoryHit`).

Schemas:

- The advertised `inputSchema` lists only the parameters this server honours (`memory_remember`: `key`, `content`, `tags`, `importance`, `ttlMs`). Old names are never advertised.
- Every tool's input schema is a loose object (no `additionalProperties: false`), so a key the tool does not advertise reaches the handler and is answered with the contract text instead of being stripped.

### Added

- The canonical contract (parameter table, `memoryJsonSchema()`, `RENAMED_MEMORY_PARAMS`, `memoryArgsError()`, `memoryFailureText()`, `formatMemoryHit()`) lives in `@seanhogg/builderforce-memory/tool-contract` and is re-exported from this package's root.
- `@seanhogg/builderforce-memory` is now a regular dependency of this package (`workspace:^`, published as `^2026.10.106`; it was an optional peer): the contract is imported from it at runtime. Release `@seanhogg/builderforce-memory` first (the release workflow does).
- The claude plugin's SKILL.md documents `limit` and `ttlMs`.
