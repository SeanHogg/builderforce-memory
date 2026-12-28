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
