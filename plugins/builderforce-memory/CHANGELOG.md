# Changelog — builderforce-memory (Claude Code plugin)

## 2026.10.106 — BREAKING

### BREAKING — the memory tools use one contract (MEM-G117)

The companion skill and README follow `@seanhogg/builderforce-memory-mcp` 2026.10.106's contract v2. If you have prompts, CLAUDE.md lines, hooks or saved tool calls that name an old parameter, change them:

| Tool | Before | After | What to change |
| --- | --- | --- | --- |
| `memory_recall` | `memory_recall(query, [k])` / `{"query": "q", "k": 3}` or `{"topK": 3}` | `{"query": "q", "limit": 3}` | rename `k` / `topK` → `limit`; same count |
| `memory_remember` | `{"ttl_days": 7}` | `{"ttlMs": 604800000}` | milliseconds: multiply days by 86400000; at most 365 days (`31536000000`) |
| `memory_remember` | `{"scope": "project"}` (ignored) | omit `scope` | it is now rejected: this server keeps one flat store |

A call that sends an old name now fails (`isError: true`) instead of being ignored, with exactly:

- `memory_recall failed: topK was renamed to limit in memory tool contract v2.` (and `k was renamed to limit …`)
- `memory_remember failed: ttl_days was renamed to ttlMs in memory tool contract v2 (it is now in milliseconds: multiply days by 86400000).`
- `memory_remember failed: scope is not supported here: this memory server keeps one flat store; omit scope.`

A failing tool's text changed from `recall failed: Error: <message>` to `memory_recall failed: <message>` (likewise for every memory tool). The tool names and their success text (`Remembered "<key>".`, `Forgot "<key>".`, ranked `• <key> score=…` lines) are the same as in 2026.10.105.
