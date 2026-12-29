# Performance review of the memory packages

The nine Run Delta performance rules reported **0 findings across 505 files** in the final scan. The earlier scans reported 162 and 128. The final scan uses version 2 of the sync-io rule in the sibling Builderforce.ai checkout at commit "b0fc62ef0". It distinguishes typed TypeScript method signatures from invocations. The original 128 included 37 such declarations.

| Rule | First review | After first pass | Final |
| --- | ---: | ---: | ---: |
| io-in-loop | 8 | 6 | 0 |
| sync-io | 120 | 107 | 0 |
| nested-iteration | 33 | 14 | 0 |
| regex-redos | 1 | 1 | 0 |
| unbounded-query, cache-bypass, superlinear-in-loop, bundle-weight, render-hot | 0 each | 0 each | 0 each |
| Total | 162 | 128 | 0 |

## Reproducing the results

Run `pnpm build` first. The performance scan requires Node 22.15 or later and the Builderforce.ai source checkout beside this repository. Supply the checkout as the first argument if it lives elsewhere.

- `pnpm performance:check` runs the deterministic runtime checks in CI and locally. Use Node 24 and a fresh build. Supply a checkout with the shared runtime scanner using `pnpm performance:check ../Builderforce.ai`. CI checks out a pinned revision of the shared scan directory.
- `node scripts/performance-findings.mjs` combines the runtime checks with nine Run Delta rules over `packages/*/src/**/*.ts` excluding `*.test.ts`. It uses the default registries, an empty before map and the full source set marked changed. It exits unsuccessfully if any finding remains.
- `pnpm bench:startup` measures five fresh processes per snapshot size with semantic recall disabled. The heap measurement follows a forced garbage collection.
- `node scripts/bench-file-transaction.mjs` times 5,000 journaled overwrites and reverse-order acknowledgement. The median covers three fresh in-memory documents and excludes disk I/O.
- `node scripts/bench-node-storage.mjs` opens two native adapters on one temporary file, verifies 40 durable writes and checks recovery from a torn main file. It exercises the default Node promises implementation.

## Runtime checks for agents

Run `pnpm build` after source changes. The probes use compiled code in a fresh Node process. Both commands print the measurements and a finding total. A result mismatch also fails the run.

- `startup-module-count` counts distinct file URLs loaded while creating the local backend with semantic recall disabled. The limit is 76. When it grows, inspect re-exported modules pulled in by imports. Using direct imports in SemanticRecall reduced the count from 111 to 76.
- `filtered-query-bytes` counts bytes requested through numeric-length typed-array constructors during a query. Fixture construction, ordinary JS allocations and existing buffer views are outside this measurement.
- `filtered-query-steps` counts cooperative yields. This catches scans that still visit unrelated rows after allocations are fixed. It cannot detect work hidden between yields.

For both query checks, ten matching IDs stay fixed while unrelated IDs grow from 200 to 100,000. Neither counter may increase. The probes verify every returned pair, including a unique edge on a sparse graph layer. Both modes now request 80 bytes at either size. Exact search yields 20 times and graph search yields 13 times.

To cover another operation, add a small and large fixture in `scripts/performance-probes.mjs`, hold the selected work constant, and assert the output against an independent expectation. Export a query with a distinct name, two sizes, and a prepare function returning run and verify callbacks. The measurement code, rules and tests live in [shared Agent Tools](https://github.com/SeanHogg/Builderforce.ai/tree/main/packages/agent-tools). Agents can pass the printed `metrics` to `analyze_run_efficiency` as `performance.runtime`. Run the check against the old build to demonstrate the finding, then rebuild and verify the fix. Keep elapsed time and garbage collection observations in benchmarks.

## Startup measurements

These are local Windows medians before and after the final pass. Wall times vary with other workloads.

| Synthetic facts | Ready before | Ready after | Heap before | Heap after |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 123 ms | 137 ms | 6.77 MiB | 6.79 MiB |
| 500 | 325 ms | 170 ms | 11.86 MiB | 7.96 MiB |
| 1,000 | 430 ms | 199 ms | 16.51 MiB | 8.85 MiB |

The empty-store measurement rose by 14 ms. The largest gain came from replaying a snapshot into an empty store in one transaction when it fits the cap. Oversized snapshots still use the per-entry eviction policy.

## Current results (2026-12-29)

Measured on an Intel Core Ultra 7 165H (22 threads, 32 GB), Windows 11 (10.0.26200), Node 26.13.1, with `memory` and `memory-mcp` 2026.10.116 and `memory-engine` 2026.10.69. The five benchmarks ran in turn, five times over. Each figure is the median of the five passes, with the lowest and highest in brackets. An earlier set of five passes the same day, taken while endpoint security and an installer were using the CPU, gave timings about two to three times higher and is not used here, apart from the durable-write failure noted below. Do not compare these timings with the before/after tables on this page, which come from other sessions.

**MCP backend startup**, semantic recall disabled. Each pass is itself the median of five fresh processes.

| Synthetic facts | Ready | First lookup | Heap after GC | RSS |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 53 ms (52–55) | 2.9 ms (2.8–2.9) | 6.21 MiB | 60.9 MiB (59.9–62.8) |
| 500 | 78 ms (75–86) | 0.5 ms (0.5–0.6) | 7.39 MiB | 66.0 MiB (65.5–68.0) |
| 1,000 | 101 ms (88–113) | 0.6 ms (0.5–0.9) | 8.27 MiB | 70.6 MiB (70.1–72.7) |

Startup rises by roughly 25 ms for each 500 facts. The lookup with 0 facts is a miss.

**Ten most similar pairs**, synthetic 32-dimensional codes. Each pass is the median of five runs.

| Mode | Cards | Time | Extra heap and buffers |
| --- | ---: | ---: | ---: |
| exact | 700 | 13 ms (13–27) | 2.00 MiB (1.97–2.07) |
| exact | 10,000 | 32 ms (31–63) | 6.76 MiB (6.35–6.81) |
| exact | 40,000 | 101 ms (99–157) | 18.87 MiB (18.36–19.26) |
| graph | 10,000 | 34 ms (33–38) | 5.81 MiB (5.74–6.03) |

**File transaction**, in memory with no disk I/O. Each pass is the median of three documents.

| Operation | Time |
| --- | ---: |
| 5,000 journaled overwrites | 5.9 ms (5.3–6.7) |
| Acknowledging them in reverse order | 2.4 ms (2.2–3.4) |

**Durable writes**, 40 writes from two adapters contending for one file. The median is 750 ms (719–859), one run per pass. The READMEs leave this figure out, because one pass failed in the earlier set taken under load. That pass stopped with `EPERM` while opening `facts.json.lock`. Creating the lock retries on that Windows error, but reading the current holder in `fileLock.ts` does not.

**Adaptation cost**, one epoch, no skipping, four adaptations per row. The model has `dModel` 32, 2 layers, hidden size 48 and 42,336 parameters.

| Window (tokens) | Positions | Per adaptation | Per 1,000 positions |
| ---: | ---: | ---: | ---: |
| 32 | 2,304 | 41 ms (41–43) | 72 ms (71–74) |
| 64 | 2,312 | 38 ms (37–38) | 65 ms (65–66) |
| 128 | 2,312 | 36 ms (35–38) | 62 ms (61–66) |

These rows come from `node packages/memory-engine/scripts/bench-adaptation.mjs --windows=32,64,128 --epochs=1 --skips=0`. `pnpm --filter @seanhogg/builderforce-memory-engine bench:adapt` runs the full default grid.

## Exact similarity search

For large indexes, the search records each node's position in each completed blocking table. Positions include padding between buckets so a distance check identifies pairs already scored. This replaces a set with one entry per candidate pair.

Run `node --expose-gc scripts/bench-similar-pairs.mjs` after building the memory package. The benchmark requests ten results from deterministic 32-dimensional codes. These local medians come from five runs per version on Node 26.13.0, alternating the old implementation (`5a4627f`) with the new one on the same inputs.

| Cards | Old time | New time | Old extra memory | New extra memory |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 377 ms | 179 ms | 21.12 MiB | 6.38 MiB |
| 40,000 | 1,638 ms | 627 ms | 53.78 MiB | 20.20 MiB |

Memory is the largest observed increase in heap plus array buffers, sampled every 128 generator steps. Sampling can miss peaks, and timings include sampling overhead. Both versions returned identical result hashes. A separate comparison matched all 1,236,958 candidate pairs in order across eight fixtures with sparse node IDs.

## What the zero covers

The rules match source patterns. In particular, sync-io checks direct named calls. It does not follow function references through adapters. Existing synchronous APIs for the installer, standalone hook, experience store, archive, injected filesystems and explicit cache flush can still block. A debounced cache save writes the temporary file asynchronously and publishes with a synchronous rename so a shutdown flush cannot be overwritten by an older pending save. Full JSON parsing and serialization still consume CPU.

- **Storage** uses asynchronous native file operations, an ordered watcher, transaction-local indexes, bounded reads for merge, and ordered bulk writes and deletes. A legacy storage port still uses sequential requests. Long-term workspace files share an eight-file concurrency limit and repeated paths keep their final value.
- **MCP** uses asynchronous startup, snapshot migration, configuration, installation and staged model publication. Snapshot mutations on a backend instance are serialized. The file port shares the persistence sequence with synchronous callers. Vector cache startup loads the file asynchronously and retains only the newest valid entries up to the configured cap.
- **Graph and retrieval** walk sparse graph rows directly, reuse buffers when counting co-changes, index reverse imports and avoid transient lists in restore and front matter parsing. Exact co-change output still needs one visit per unordered pair. Passage containment still searches retained text.
- **Engine** reuses a sampling buffer for each generation, indexes architecture and token membership, and validates dotted task IDs with disjoint single-character and dot-letter alternatives.

## Earlier changes

| File and original lines | Change |
| --- | --- |
| factImport 35,57 | Batch overwrites in groups of 256 within the transaction. Merge was batched in the final pass. |
| factRetention 64, syncJournal 32,37,43 | Batch deletes and updates on both built-in adapters. The file adapter compacts rows in order and builds a position map only on the second distinct key. IndexedDB queues up to 64 requests at once. A shared compatibility helper handles older storage ports. |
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
