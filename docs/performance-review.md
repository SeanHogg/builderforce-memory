# Performance review of the memory packages

Run Delta (Builderforce.ai b8a8f950f) scanned `packages/*/src/**/*.ts` excluding `*.test.ts`. Each rule used the default registries, an empty before map and the full source set marked changed. Counts include separate calls on the same line. No rules were suppressed.

| Rule | Before this pass | After |
| --- | ---: | ---: |
| io-in-loop | 8 | 6 |
| sync-io | 120 | 107 |
| nested-iteration | 33 | 14 |
| regex-redos | 1 | 1 |
| unbounded-query, cache-bypass, superlinear-in-loop, bundle-weight, render-hot | 0 each | 0 each |
| Total | 162 | 128 |

The net reduction is 34 flags. The remaining 128 include 40 false positives and 88 operations retained after review. These counts describe static matches. They do not measure memory savings or time spent in an operation.

## Repeating the measurements

After `pnpm build`, run `node scripts/bench-file-transaction.mjs` to time 5,000 overwrites with journaling and reverse-order acknowledgement. The script reports the median of three runs with fresh in-memory documents. It excludes serialization, file locks and disk writes. Use `pnpm bench:startup` separately for fresh-process startup time and memory with synthetic snapshots and semantic recall disabled.

## Changes by original source line

| File and original lines | Change |
| --- | --- |
| factImport 35,57 | Batch overwrites in groups of 256 within the transaction. Merge still reads the latest value for each key. |
| factRetention 64, syncJournal 32,37,43 | Batch deletes and updates on both built-in adapters. The file adapter compacts rows in order and builds a position map only on the second distinct key. IndexedDB queues up to 64 requests at once. Two shared compatibility loops remain. |
| shared-json-file 143 | Attempt best-effort temporary file cleanup directly. |
| claude-hooks 402,407,443–444 and install 55 | Use recursive directory creation and avoid redundant settings probes. |
| server-spec 77 | Reuse the snapshot metadata already read for migration. |
| memory-store 265,463 | Use asynchronous recursive directory creation and remove the obsolete filesystem type. |
| nodeFileAdapter 148,166,195,205 | Remove existence probes before mkdir and read. Check for deletion on stat failure only. |
| anomaly_composite 141 | Reuse a single ordered training array for leave-one-out fits. The fits themselves still run. |
| codemapAreas 73, narrationOverlap 100, runElision 88 | Index ancestor paths, reuse word sets on demand and delete elided entries from an ordered set. |
| filter 86, timeSeries 77 | Index string membership and normalize in place without a large argument spread. |
| build 318–319, cards 61 | Avoid temporary path arrays and remove the empty entry directly from the set. |
| coChange 302–303,338 and judgeCalls 125 | Index commit references, count hidden partners directly and reuse per-file entity matches. |
| fixpointRules 156–158 | Track row counts and reuse unchanged rows in the private working map. |
| guards 118,231,233 and partitions 40 | Advance through ordered scopes and avoid repeated unsuccessful closing-brace searches. |

## Remaining calls by current source line

The file paths below are relative to packages/. Repeated line numbers represent distinct matches. The highest remaining latency risks are synchronous JSON parsing, snapshot writes and startup loading of the vector cache. The file adapter trades temporary index memory for fewer scans during multi-key transactions.


### io-in-loop

| File | Lines | Decision | Reason |
| --- | --- | --- | --- |
| `memory/src/workspace/longTerm.ts` | 179, 179 | Retain | Compare before writing to avoid dirtying unchanged files and preserve ordering for repeated paths. |
| `memory/src/storage/factImport.ts` | 49, 77 | Retain | Merge decisions include earlier writes to the same key. Single writes also support adapters without bulk methods. |
| `memory/src/storage/factMutations.ts` | 26 | Retain | Sequential fallback for adapters without deleteMany. |
| `memory/src/storage/syncJournal.ts` | 48 | Retain | Sequential fallback for adapters without putMany. |

### sync-io

| File | Lines | Decision | Reason |
| --- | --- | --- | --- |
| `memory-mcp/src/persistence/shared-json-file.ts` | 21, 22, 28, 29, 30 | False positive | Type declarations only. No runtime call. |
| `memory-mcp/src/persistence/shared-json-file.ts` | 100, 109, 138, 149, 151, 164, 168, 171, 172, 172, 180, 183, 183 | Retain | The synchronous archive API checks freshness before reading and publishes staged writes after backup. Minimal filesystem implementations need the copy fallbacks. |
| `memory-mcp/src/model/evermind-package.ts` | 38, 39, 40, 41, 42, 43 | False positive | Type declarations only. No runtime call. |
| `memory-mcp/src/install/claude-hooks.ts` | 402, 403, 407, 408, 412, 413, 415, 442 | Retain | CLI installation writes hook files, backs up existing settings and preserves unrelated entries before publication. |
| `memory-mcp/src/install/install.ts` | 18, 19, 20, 21, 22 | False positive | Type declarations only. No runtime call. |
| `memory-mcp/src/install/install.ts` | 55, 59, 59, 61, 66, 66, 70, 70 | Retain | Host detection, config loading and backup before replacement run in the installer. |
| `memory-mcp/src/install/local-runtime.ts` | 20, 21, 22 | False positive | Type declarations only. No runtime call. |
| `memory-mcp/src/install/local-runtime.ts` | 55, 73, 75, 76, 88 | Retain | Installation waits for npm completion, guards the private manifest and checks the installed executable. |
| `memory-mcp/src/install/server-spec.ts` | 65, 83, 84, 103, 106, 114, 116, 117, 120, 130, 130, 132 | Retain | Migration checks both paths and stages missing data before publication. Directory copying and cleanup run during migration. |
| `memory-mcp/src/experience/host.ts` | 54, 55 | False positive | Type declarations only. No runtime call. |
| `memory-mcp/src/experience/host.ts` | 129, 134 | Retain | Create the episode directory when enabled and remove a verified episode on explicit forget through the synchronous host API. |
| `memory-mcp/src/experience/train.ts` | 180, 182, 183 | Retain | Finish backup and staged model publication before updating the ledger. Concurrent publication to the same filenames would need coordination. |
| `memory-mcp/src/embedding/evermind-embedder.ts` | 78, 79, 80 | False positive | Type declarations only. No runtime call. |
| `memory-mcp/src/embedding/evermind-embedder.ts` | 182, 224 | Retain | The constructor reads the persisted cache once. Debounced writes also support immediate shutdown flush. Parsing the full cache can still delay startup. |
| `memory/src/storage/fileLock.ts` | 22, 23, 25, 26 | False positive | Type declarations only. No runtime call. |
| `memory/src/storage/fileLock.ts` | 70, 108, 114, 146, 155 | Retain | Check stale owners, acquire exclusively, publish the PID and unlink on release. Keep the critical section ordered. Retry waits are asynchronous. |
| `memory/src/storage/nodeFileAdapter.ts` | 63, 64, 65, 66, 67, 68, 71, 72, 73 | False positive | Type declarations only. No runtime call. |
| `memory/src/storage/nodeFileAdapter.ts` | 148, 153, 157, 158, 168, 185, 196, 199, 219, 221, 226, 228 | Retain | Open and recover corrupt snapshots, reload on stamp changes and publish staged writes under the lock. Changing these calls requires preserving rollback and reader visibility. |

### nested-iteration

| File | Lines | Decision | Reason |
| --- | --- | --- | --- |
| `memory-mcp/src/restore.ts` | 131 | Retain | Check full normalized prefixes only within a matching prefix bucket so ambiguous restores remain detectable. |
| `memory-mcp/src/install/claude-hooks.ts` | 432 | Retain | Inspect each hook within its group for a fixed set of modes to prevent duplicate installation. |
| `memory-engine/src/lm/evermind_lm.ts` | 932 | False positive | Separate passes over logits for normalization and sampling. The loops are siblings. |
| `memory-engine/src/import/foreign/registry.ts` | 76 | Retain | The small ordered adapter registry resolves overlapping architecture names by precedence. |
| `memory-engine/src/export/hf.ts` | 63 | Retain | Deduplicate at most four special token IDs. |
| `memory-engine/src/experience/approval.ts` | 27 | Retain | A fixed CJK vocabulary requires substring matches without word boundaries. |
| `memory/src/retrieval/knowledge-index/pairs.ts` | 42 | Retain | Each HNSW layer can contribute distinct neighbors for a node. |
| `memory/src/rag/assembleContext.ts` | 59 | Retain | Substring containment across retained citation blocks prevents duplicates within the token budget. |
| `memory/src/knowledge/build.ts` | 269 | Retain | Each co-change pair contributes an edge. Wide runs can still produce quadratic output. |
| `memory/src/knowledge/coChange.ts` | 194 | Retain | Exact pair frequencies require enumerating pairs within eligible commits. Commit width limits the work. |
| `memory/src/knowledge/partitions.ts` | 41 | False positive | A successful search advances past the brace and a failed search is remembered. Total search distance is linear. |
| `memory/src/knowledge/partitions.ts` | 103 | Retain | Validate each glob once across the per-partition lists. |
| `memory/src/knowledge/rules/rules.testkit.test-util.ts` | 67 | Retain | This test fixture checks mutual imports and does not run in production. |
| `memory/src/ingest/docsExtract.ts` | 173 | Retain | Parse each front matter list on its own line. Work scales with the list length. |

### regex-redos

| File | Lines | Decision | Reason |
| --- | --- | --- | --- |
| `memory-engine/src/evermind/ml_head.ts` | 14 | False positive | A literal dot separates segments and the character classes exclude dots. Segment boundaries are unambiguous even on failed matches. |
