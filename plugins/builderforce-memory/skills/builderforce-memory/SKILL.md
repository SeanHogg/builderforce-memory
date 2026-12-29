---
name: builderforce-memory
description: Token-saving persistent memory. Recall durable facts (decisions, fixes, project context, user preferences) instead of re-reading files or chat history, and remember new durable facts as you learn them.
---

# builderforce-memory — the conductor

Persistent memory backed by the `builderforce-memory` MCP server. The point is
**token reduction**: pull a small relevant slice from memory instead of re-reading
the full file/history. The install also wires hooks so this is largely automatic:
the SessionStart digest, contextual recall on each prompt, and an autonomous Stop
capture that won't let a durable correction go unrecorded.

## Tools
- `memory_recall(query, [limit])` — the `limit` most relevant memories. First move on a task.
- `memory_get(key)` — exact lookup by key.
- `memory_recall_by_tag(tag, [limit])` — everything under a tag.
- `memory_remember(key, content, [tags], [importance], [ttlMs])` — store ONE durable fact.
  `ttlMs` is MILLISECONDS (one day = 86400000).
- `memory_history(key, [at])` — how a fact changed, or what it said at an ISO time.
- `memory_forget(key)` — drop a superseded fact.
- `memory_compact(keys)` — stub facts the local Evermind has absorbed (proven by a
  recall probe; the original is archived, so recall still returns it).
- `memory_restore(file|json)` — bring back the text of memories marked
  "(content lost — re-verify before relying on it)" from an export.

A memory labelled "(content lost — re-verify before relying on it)" is a one-line pointer whose full
text is gone: treat it as a lead, verify it before acting on it.

The parameters are camelCase and the same on every memory server. `topK`, `k` and `ttl_days` no longer
exist: a call that sends one fails with a message naming `limit` / `ttlMs`.

## Discipline
Reuse a stable key to REPLACE a fact (write-through), don't append duplicates.
Store decisions, non-obvious fixes, project constraints, user preferences — one
tight line each. Not things git already records or one-off turn details.
