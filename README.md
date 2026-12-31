# BuilderForce Memory

> Part of [Builderforce open source](https://builderforce.ai/open-source): the MIT projects Builderforce.ai is built on.

Memory and knowledge for **any AI agent**, with the model that can serve it. It runs in the browser, in Node and in a Worker, and is not tied to BuilderForce or to one LLM provider. It includes:

- **Agent memory**: a persistent fact store with hybrid recall, plus Write-Through Cognition, which replaces stale beliefs instead of piling them up.
- **A directory knowledge graph**: reviews a folder into linked facts that go stale when their source changes.
- **Enterprise RAG**: ingestion, vector-store adapters and tenant-scoped retrieval with citations.
- **Agent orchestration, telemetry and evaluation**: resumable agent graphs, cost and latency tracing, and a launch gate.
- **An on-device model engine**: WebGPU Mamba models and the CPU language model behind BuilderForce Models, with training, import and export.
- **An MCP server** with a one-command installer for Claude Code, Cursor, VS Code and other MCP hosts.

To give your coding agent memory now, run `npx -y -p @seanhogg/builderforce-memory-mcp builderforce-memory-install`.

## Where this fits
Part of BuilderForce's **Idea → Make → Run → Measure → Reach** method ([definitions](https://github.com/SeanHogg/Builderforce.ai/blob/main/docs/specs/README.md)). This repo is **BuilderForce Memory**, with the engine behind BuilderForce Models. (`Evermind*` API names are kept for compatibility.) It is the state and knowledge layer under **every stage**: agents remember and recall instead of re-reading, and what one stage learns is available to the next.

**[BuilderForce.ai](https://builderforce.ai) is the flagship deployment**, not the boundary: it trains a custom SSM in the browser, exports a model, and pushes it to an agent runtime where it runs as **a BuilderForce model — the model itself**, not just memory bolted onto someone else's LLM. A BuilderForce model is the whole brain: its own shared-expert generator (the *cortex* that does reasoning and language), a write-through knowledge memory (the *hippocampus*), and a trainable affective layer (the *limbic* system). A request can be served by BuilderForce Models directly — `evermind/<ref>` traffic is generated on-device, not forwarded to Claude/GPT — and external frontier models stay an *optional* routing choice rather than a hard dependency. The same framework is reusable by other agents off the shelf.

## Packages

| Package | Layer | Responsibility |
|---|---|---|
| [`@seanhogg/builderforce-memory-engine`](packages/memory-engine) | **Engine** | WebGPU Mamba-1/2/3 and hybrid models, the CPU `EvermindLM`, LoRA / QLoRA training, model import and export (safetensors, ONNX, GGUF), image and video codecs, the limbic model, the ML task catalog, and experience (Train Once). Zero runtime dependencies. |
| [`@seanhogg/builderforce-memory`](packages/memory) | **Runtime** | `MemoryStore`, **Write-Through Cognition** (`EvermindCognition`), the directory knowledge graph, workspace memory and code maps, LLM bridges, routing, distillation and sessions, and the enterprise layers: ingestion, vector stores, RAG, orchestration, telemetry and evaluation. Uses `memory-engine` as a peer dependency. |
| [`@seanhogg/builderforce-memory-mcp`](packages/memory-mcp) | **MCP server** | stdio and HTTP MCP servers and the `builderforce-memory-install` CLI (MCP host configs, Claude Code hooks), built on the runtime. |

The engine/runtime split is deliberate: the engine is zero-dep and WebGPU-pure and can be consumed standalone; the runtime pulls in LLM-vendor bridges. Flattening them would force engine-only consumers to drag in vendor code and vice versa. The runtime and the MCP server release in lockstep from one pipeline; the engine is versioned on its own (currently `2026.10.69`). One pipeline kills the publish-drift bug class that the separate-repo setup suffered (bumping one version without publishing + regenerating the consumer lockfile).

## Choose a package

| You want to | Use | Start here |
|---|---|---|
| Give Claude Code, Cursor, VS Code or another MCP host a memory | `@seanhogg/builderforce-memory-mcp` | [MCP README](packages/memory-mcp/README.md) |
| Store and recall facts in your own app or agent | `@seanhogg/builderforce-memory` | [Memory system](packages/memory/README.md#memory-system) |
| Review a folder into a knowledge graph | `@seanhogg/builderforce-memory/knowledge` | [Knowledge graph](packages/memory/README.md#knowledge-graph-seanhoggbuilderforce-memoryknowledge) |
| Build RAG over company data | `…/ingest`, `…/vectorstore`, `…/rag` | [Enterprise architecture](#enterprise-architecture) |
| Coordinate, trace and evaluate agents | `…/orchestration`, `…/telemetry`, `…/eval` | [Enterprise architecture](#enterprise-architecture) |
| Cut LLM spend | `@seanhogg/builderforce-memory` | [Cutting token cost](#cutting-token-cost) |
| Train, import, export or run a model on the device | `@seanhogg/builderforce-memory-engine` | [Engine README](packages/memory-engine/README.md) |

Every subpath of the runtime is listed in its [entry points table](packages/memory/README.md#entry-points).

## Performance

Measured 2026-12-29 on an Intel Core Ultra 7 165H, Windows 11, Node 26.13.1. Each
figure is the median of five passes, with the range in brackets. Read the timings
as local medians, not guarantees: a busy machine can take two to three times as long.

| Measure | Result | Reproduce |
|---|---|---|
| MCP backend ready with 0 / 500 / 1,000 facts | 53 (52–55) / 78 (75–86) / 101 (88–113) ms | `pnpm bench:startup` |
| Heap after GC, same sizes | 6.21 / 7.39 / 8.27 MiB | same |
| Ten most similar pairs among 10,000 / 40,000 cards | 32 (31–63) / 101 (99–157) ms | `node --expose-gc scripts/similar-pairs.bench.mjs` |
| 5,000 journaled overwrites, in memory | 5.9 (5.3–6.7) ms | `node scripts/file-transaction.bench.mjs` |
| Right turn in the top five, 1,981 LoCoMo questions, keywords only | 0.544 (0.106 up to 2026.10.116) | `pnpm bench:recall --dataset locomo --download --limit 0` |
| Right session in the top five, 470 LongMemEval questions, keywords only | 0.926 (0.829 up to 2026.10.116) | `pnpm bench:recall --dataset longmemeval --download --limit 0` |

Run `pnpm build` first. Startup is measured with semantic recall disabled; an embedder
adds time. The pairs benchmark uses synthetic 32-dimensional codes, and the overwrites
exclude disk I/O. The full results, including durable writes and adaptation cost, are in
[docs/performance-review.md](docs/performance-review.md#current-results-2026-12-29).

### Against other memory products

**BuilderForce Memory has the highest score of six products on the same LoCoMo test**, statistically tied with
agentmemory and ahead of the other four. The score is the share of 1,531 questions where every turn needed
for the answer is in the first five results, with no language model.

| Compared with | BuilderForce Memory | Other product | Winner |
|---|---:|---:|---|
| agentmemory 0.9.37 | 58.13% | 56.11% | Tie: within the margin of error |
| Mem0 2.2.1 | 58.13% | 53.69% | **BuilderForce, 1.08×** |
| Supermemory Local 0.0.9 | 58.13% | 44.42% | **BuilderForce, 1.31×** |
| LangGraph `InMemoryStore` | 58.13% | 43.83% | **BuilderForce, 1.33×** |
| Hindsight 1.3.2 | 58.13% | 22.86% | **BuilderForce, 2.54×** |

On LongMemEval, BuilderForce Memory (85.96% of 470 questions) and agentmemory (87.02%) are also tied.

We ran only our own rows. The others are
[published by agentmemory](https://github.com/rohitg00/agentmemory/blob/HEAD/docs/benchmarks/2026-12-15-retrieval.md),
which ran the other products in reduced local setups, so their full versions may do better. These are retrieval
scores, not the answer accuracy that Mem0, Zep and Hindsight publish. Both we and agentmemory tuned on LoCoMo.
[How it compares](docs/memory-comparison.md) has the limits of the test, the features and help picking one. The
method is in [memory benchmarks](docs/memory-benchmarks.md).

Model quality and token savings in live use have no published result yet.

## Cutting token cost

BuilderForce Memory ships three layers that reduce LLM spend, in increasing power. All are **portable** — the same code runs in the browser (WebGPU SSM) and in Node (through the `webgpu` package) because the embedder and storage are injected, never hard-wired.

| Layer | What it does | Saves |
|---|---|---|
| **Prompt caching** ([`AnthropicBridge`](packages/memory/src/bridges/AnthropicBridge.ts) `cacheSystem`) | Marks the stable system prompt as an Anthropic `cache_control` block | The provider's cached-input discount, ~90% on the cached prefix (cost, not count). Not measured in this repo |
| **Exact-match cache** ([`CachingBridge`](packages/memory/src/bridges/CachingBridge.ts) + [`ResponseCache`](packages/memory/src/bridges/ResponseCache.ts)) | Reuses byte-identical completions | Eliminates duplicate calls (retries, identical fan-out) |
| **Semantic cache** ([`SemanticCache`](packages/memory/src/cache/SemanticCache.ts) + [`SemanticCachingBridge`](packages/memory/src/bridges/SemanticCachingBridge.ts)) | Reuses a prior answer when the new prompt is within a cosine **threshold** of one already answered — catches paraphrases | Avoids frontier calls entirely on semantically-repeated prompts |

The semantic cache is the real lever. It is **read-through with two tiers**, mirroring an L1-Map / L2-KV cache:

- **L1** — an in-process vector list, scanned locally with on-device SSM embeddings (free, offline-capable).
- **L2** — an optional shared backend ([`FetchSemanticCacheBackend`](packages/memory/src/cache/FetchSemanticCacheBackend.ts) → the BuilderForce.ai gateway), so a paraphrase answered by the **web app** is reusable by an **agent** and vice-versa.

```ts
import { SemanticCache, FetchSemanticCacheBackend, AnthropicBridge } from '@seanhogg/builderforce-memory';

const cache = new SemanticCache({
  embed: (t) => runtime.embed(t),                                   // on-device SSM (free)
  l2: new FetchSemanticCacheBackend({ baseUrl, apiKey }),           // shared via the gateway
  threshold: 0.92,
});

const { response, cached, tier } = await cache.getOrGenerate(
  prompt,
  () => bridge.generate(prompt),                                    // only runs on a miss
);
```

Memory-backed fact injection is semantic too: [`SSMAgent`](packages/memory/src/agent/SSMAgent.ts) defaults to `factSelection: 'semantic'`, injecting only the top-`maxFacts` embedding-relevant facts each turn (paraphrase-robust, smaller prompts) instead of an exact key-substring match.

### Agent runs: code maps and a cache-safe working memory

Two more levers sit in the `/working` subpath, for agent loops rather than single prompts. Details and the full API are in the [runtime README](packages/memory/README.md#working-memory-and-code-maps-seanhoggbuilderforce-memoryworking).

| Lever | What it does | Saves |
|---|---|---|
| **Code maps** (`consolidate` / `mergeConsolidated`) | At run end, turns the files a run changed and opened (≥ 3, successful calls only) into one `codemap:<area>` memory. The next question on that area recalls the map and opens those files first. | Repeat search / glob / read turns on areas the agent has already worked in |
| **Working memory brief** (`WorkingMemory.brief()` + `volatileTail()`) | Restates what the run already read and changed once compaction has dropped those results, so the model stops re-reading them | Re-read turns on long runs |
| **Chunked windowing** (`buildWorkingTranscript`) | Drops old turns a chunk at a time, so the start of the history stays fixed for many turns | Keeps provider prompt-cache hits on long runs |

**The cache rule.** Per-turn content goes in ONE trailing `<run-state>` message (`volatileTail()`), built fresh for each request and never written into the transcript or the system prompt. Anywhere else it moves the cached prefix every turn and raises cost instead of cutting it. A host whose SDK can only insert into the persisted transcript (for example the Claude Agent SDK's `PostToolUse` `additionalContext`) should skip `brief()` and keep the code maps.

### Compaction is lossless

`memory_compact` (in [`memory-mcp`](packages/memory-mcp)) shrinks a fact the local model has absorbed to a one-line `[absorbed→Evermind vN] <first line>` stub — but never at the cost of the fact:

- **Probe first.** A cloze question generated from the fact is put to the configured BuilderForce model (`BUILDERFORCE_MEMORY_MODEL`). If the model cannot answer it, or no model is loaded, the fact stays uncompacted and the tool says why.
- **Archive before stub.** The full original is written to `memory.archive.json` beside the snapshot *before* the body becomes a stub. The archive is merged into, never pruned, so it survives the snapshot being rebuilt or rewritten by another process and the 10,000-entry cap's eviction. `memory_recall` / `memory_get` resolve a stub to its archived original.
- **Backups.** Every overwrite of a shared store file rotates the previous version into `.bak.1` … `.bak.3`.
- **Lost content is labelled, then recoverable.** A stub with no archived original (compacted before archiving existed) is flagged `contentLost`: the boot log counts them, and recall plus the Claude Code SessionStart / UserPromptSubmit hooks inject them importance-demoted with the label *"(content lost — re-verify before relying on it)"*. `memory_restore` brings the text back from a `[{key, content}]` export or the BuilderForce model coordinator's `[{id, text}]` `mem:` dump (matched by key, else uniquely by first line), archiving it beside the stub.

One memory file: the installer, both server bins and the hook script share `resolveMemoryFile()` — `BUILDERFORCE_MEMORY_FILE`, else whichever of `~/.builderforce-memory/memory.json` / the legacy `~/.claude/builderforce-memory/memory.json` holds the live store (the most recently written when both do, logged; neither is deleted), else the canonical path.

## Write-Through Cognition (BuilderForce Models)

Caching keeps *answers* fresh; **cognition keeps *knowledge* fresh.** A frozen model — or an append-only memory — drifts: stale and current facts pile up under different keys until something reconciles them by hand. [`EvermindCognition`](packages/memory/src/cognition/EvermindCognition.ts) closes that gap. It is the model-knowledge analogue of a write-through cache with a conflict resolver, so a belief is **replaced on write**, never appended into a reconciliation backlog. This is what lets BuilderForce Models' knowledge stay current without a manual reconcile step.

Every candidate fact flows through one pipeline:

> Canonicalize (stable subject key) → recall incumbent → evaluate evidence → reconcile (**augment | confirm | supersede | reject**) → write-through

- **Stable subject key** — facts about the same subject collide and replace, instead of accumulating under per-run ids. This is the anti-drift fix.
- **Evidence-gated** — a *conflicting* fact only supersedes the incumbent when ground-truth evidence favours it. The [`EvidenceGatherer`](packages/memory/src/cognition/types.ts) is injected, so the evidence source is surface-specific (IDE file tools, a DB probe, an HTTP check); `workspacePresenceGatherer` ships for the common "is it still on disk?" case.
- **Write-through recall** — `recall()` is served from a version-token cache that invalidates the instant knowledge changes — the same invalidate-on-write rule as the semantic cache, applied to beliefs.

```ts
import { EvermindCognition, workspacePresenceGatherer, MemoryStore } from '@seanhogg/builderforce-memory';

const cog = new EvermindCognition({ store: new MemoryStore() });

// Seed a (soon-to-be) stale belief.
await cog.commit({ subjectKey: 'pkg:ssm-stack', content: 'SSM stack = MambaKit + SSMjs' });

// Re-observe: evidence from the real workspace decides the conflict.
const r = await cog.commit(
  { subjectKey: 'pkg:ssm-stack', content: 'SSM stack = builderforce-memory monorepo' },
  workspacePresenceGatherer({
    list: () => listWorkspace(),                  // e.g. the IDE `list_files` control tool
    mustExist:   ['builderforce-memory/'],
    mustBeAbsent: ['MambaKit/', 'SSMjs/'],
  }),
);
// r.verdict === 'supersede' → exactly one belief held, the stale one retired (replace, not append)
```

`EvermindCognition` is store- and surface-agnostic — the `CognitionFactStore` interface is satisfied structurally by `MemoryStore` (no adapter) — so the same loop runs in the IDE, on-prem, cloud, and the browser.

## Enterprise architecture

Caching cuts the bill and cognition keeps knowledge current, but neither answers the questions an enterprise buyer actually asks before signing: *can it read our data, will it leak across tenants, what did that answer cost, and how do we know it got better?* Those four questions are what this layer exists to answer. Each is a port with adapters behind it, so a customer's existing stack is an adapter choice rather than a rewrite.

| Layer | Entry point | Subpath export | Answers |
|---|---|---|---|
| **Ingestion** | `IngestionPipeline` | `@seanhogg/builderforce-memory/ingest` | Can it read our data — structured *and* unstructured — and stay current? |
| **Vector store** | `VectorStore` port + adapters | `…/vectorstore` | Can it run against the database we already have, with our tenancy rules? |
| **Retrieval** | `EnterpriseRetriever` | `…/rag` | Are the answers grounded, scoped, and citable? |
| **Orchestration** | `AgentGraph` + patterns | `…/orchestration` | Can agents coordinate, pause for a human, and resume after a crash? |
| **Telemetry** | `Tracer` + `MetricsRegistry` | `…/telemetry` | What did it cost, how fast was it, and where did it go wrong? |
| **Evaluation** | `EvalHarness` | `…/eval` | How do we know it is good enough to launch — and still is? |

### Ingestion — structured and unstructured through one path

A support-ticket export (rows, typed columns) and a policy document (prose) reach the index through the same pipeline; the difference is which parser ran, not which system was built. Structure that survives parsing becomes **filterable metadata**, which is what makes *"summarise open P1 tickets about billing"* answerable — `status` and `priority` are database predicates rather than something the embedding has to imply.

```ts
import { IngestionPipeline, InMemoryIngestManifest } from '@seanhogg/builderforce-memory/ingest';
import { MemoryVectorStore } from '@seanhogg/builderforce-memory/vectorstore';

const pipeline = new IngestionPipeline({
  store   : new MemoryVectorStore(),
  embed   : (texts) => embedder.embedBatch(texts),
  manifest: new InMemoryIngestManifest(),   // enables `diff` sync
  tracer,
});

await pipeline.ingest([
  { id: 'policy.md', tenantId: 'acme', title: 'Retention Policy',
    content: { kind: 'text', text: markdown, mediaType: 'text/markdown' } },
  { id: 'tickets',   tenantId: 'acme', acl: ['support'],
    content: { kind: 'rows', rows: ticketRows, rowIdField: 'id' } },
]);
```

What makes it a pipeline rather than a loader script is everything that happens on the **second** run: chunk ids are deterministic (a re-run overwrites instead of duplicating), content hashes mean only changed chunks are re-embedded, vanished chunks are deleted, one malformed document fails alone and is reported by id, and `forget(sourceId)` erases a source completely. Builtin parsers cover markdown (keeping the full heading breadcrumb), HTML, JSON, CSV/TSV and typed rows; a new format is a `ParserRegistry` entry, not a branch.

### Vector store — a port, not a vendor

Enterprises rarely get to choose the vector database; it is already pgvector in their Cloud SQL, Vertex AI Vector Search because they are a GCP shop, or Qdrant because platform standardised on it. So the store is a port and every adapter is infrastructure:

- **`MemoryVectorStore`** — in-process, HNSW-backed, with BM25 keyword search. The default, the test double, and the honest answer for edge deployments.
- **`RestVectorStore`** — one adapter over a **dialect registry**. `evermind` (the contract this package defines), `qdrant`, `pinecone` and `vertex-ai` ship; `registerDialect()` adds your own.

Filters are **data**, not predicates, because a `(record) => boolean` cannot be pushed down to a remote database — it forces fetch-everything-then-filter, which is both slow and a leak. When a dialect cannot express a clause, `translateFilter` returns it as a **residual** that the store applies locally after over-fetching. A clause is never silently dropped, which on an ACL clause would be a cross-tenant leak.

**Tenancy is compiled, not remembered.** An `AccessScope` becomes a filter that is AND-ed into every read, and it fails *closed*: ingestion always writes a non-empty `acl` (defaulting to `['*']`), so a record written without one matches nothing rather than everything.

```ts
const hits = await store.query({
  vector, topK: 5,
  scope: { tenantId: 'acme', principals: ['sec-team'], maxSensitivity: 3 },
});
```

### Retrieval — hybrid, scoped, cited

`EnterpriseRetriever` runs dense and lexical arms concurrently, fuses them with RRF, reranks with MMR for diversity, and optionally hands the result to a reranker. Dense retrieval alone misses exact tokens — error codes, SKUs, clause numbers; lexical alone misses paraphrase.

It is also honest about degradation: against a store with no lexical index it reports `mode: 'dense-only'` rather than quietly returning worse answers. And with no passages in scope it **refuses**, because a confident answer with no evidence is the exact failure that kills pilots.

```ts
const { answer, result } = await retriever.answer(question, bridge, {
  scope: { tenantId: 'acme', principals: ['support'] },
});
// answer cites passages as [1], [2] …; result.passages carries title + uri for each
```

### Orchestration — multi-agent as a stateful graph

`AgentGraph` executes in **supersteps**: a frontier of nodes runs concurrently, their partial updates merge through declared channel reducers, and the next frontier comes from the edges. The three hard parts of multi-agent work fall out of that model — concurrent fan-out is just a bigger frontier, a merge conflict has a declared answer instead of a race, and the state between supersteps fully describes the run, so a checkpoint written there resumes it exactly.

That last property is why crash recovery, human-in-the-loop approval and time-travel debugging are one mechanism here rather than three features:

```ts
const graph = new AgentGraph({ interruptBefore: ['publish'], checkpointer, tracer });
const paused = await graph.invoke(input, { threadId });   // reason: 'interrupted'
await graph.resume(threadId, { draft: humanEditedDraft }); // edits merge through the same reducers
```

Three patterns ship on top, and they compose — a supervisor's worker can be a ReAct agent:

- **`createReactAgent`** — interleaved reasoning and tool use. The iteration cap is enforced in the routing rather than asked for in the prompt, and a malformed action or a failing tool comes back as an *observation* the model can recover from, never an exception that ends the run.
- **`createReflectionAgent`** — generate → critique → revise, bounded. Reflection pays only when the critic may be harsh *and* the loop may stop; both limits are code, not prompt.
- **`createSupervisor`** — hierarchical delegation. Workers return a **result**, not their transcript, which keeps the supervisor's context from growing into the sum of everything its workers read.

### Telemetry — LLM-native metrics on one span stream

Metrics are a *projection* of the trace stream rather than a second instrumentation path that can drift out of agreement with it. Attach `MetricsRegistry` as a `Tracer` exporter and tokens/sec, cost-per-request, TTFT and cache-hit rate fall out of traffic that is already traced.

```ts
const registry = new MetricsRegistry();
const tracer   = new Tracer({ exporter: registry });
const bridge   = new InstrumentedBridge(new AnthropicBridge({ apiKey }), { tracer });

registry.llm().tokensPerSecond;         // throughput the user feels
registry.llm().avgCostPerRequestUsd;    // the unit that ties spend to a decision
registry.llm().localCacheHitRate;       // the lever that moves cost
registry.llm().unpricedCalls;           // honesty: never billed at a silent zero
```

Every bridge reports what its last call actually consumed, so cost is **measured, not estimated** — and Anthropic's three-way input split (fresh / cache read / cache write) is priced at three different rates, because folding them together overstates spend by ~10× on exactly the cache-heavy traffic this package is tuned to produce. Spans export to any OTLP/HTTP collector (Cloud Trace, Datadog, Honeycomb, Tempo) using GenAI semantic conventions, over `fetch` rather than the OpenTelemetry SDK, so the package still runs in a browser and in a Worker.

### Evaluation — the launch gate

Projects die either because nobody can say whether the system is good enough, or because it regressed silently after launch. Both are the same missing artefact: a dataset, comparable scores, and a threshold a build can fail on.

```ts
const report = await new EvalHarness({
  graders: [noError, retrievalRecall, citationValidity, substringChecks],
  gate   : { minPassRate: 0.9, minGraderScore: { 'retrieval-recall': 0.85 }, maxMeanCostUsd: 0.01 },
  tracer,
}).run(dataset, target);

console.log(formatReport(report));
if (!report.gate.passed) process.exit(1);
```

Two graders matter most and generic LLM evals omit both. **`retrievalRecall`** asks whether the right source came back at all — a generation score cannot distinguish "reasoned badly" from "was handed nothing", and those have opposite fixes. **`citationValidity`** catches an answer citing `[7]` when six passages were supplied; that scores fine on similarity and fails an audit. Cost and latency are graded alongside quality, because a quality-only harness quietly ships an unaffordable system. A gate with no thresholds reports itself as **vacuous** rather than green.

### Google Cloud

`VertexAIBridge` and `VertexAIEmbedder` serve GCP deployments, and the `vertex-ai` dialect maps this filter algebra onto Vertex `restricts` / `numericRestricts`. Auth is **injected, never owned** — supply `getAccessToken` and the same code runs under Application Default Credentials locally, Workload Identity on GKE, and an impersonated token in CI, without this package taking on a credential lifecycle or a Node-only vendor SDK.

Vertex AI Vector Search stores vectors and restricts but **not text**, so its dialect declares `storesText: false` and the store hydrates chunk text through a `textResolver` (Firestore, BigQuery or GCS beside the index). Pretending otherwise would return matches with empty text and an answer with no evidence.

> **Validation status.** The `qdrant`, `pinecone` and `vertex-ai` dialects and the Vertex bridge are covered by unit tests that assert the emitted request bodies and parse recorded response shapes. They have **not** been exercised against live services from this repository, which has no credentials for them — see the Gap Register.

### Discovery

[`docs/enterprise-discovery.md`](docs/enterprise-discovery.md) is the technical discovery guide: the questions to ask a customer, which answer maps to which port, and the decisions that must be made before a line of integration code is written.

## Technical report & peer review

The architecture is written up as a formal, peer-review-grade technical report, with the SSM cortex, Write-Through Cognition, and the limbic layer specified mathematically (including a monoid-scan proof and the single-incumbent invariant). It lives in [`publication/evermind/`](publication/evermind):

- **[`evermind-architecture.pdf`](publication/evermind/evermind-architecture.pdf)** (source: [`.tex`](publication/evermind/evermind-architecture.tex), readable [`.html`](publication/evermind/evermind-architecture.html)) — the manuscript. It deliberately scopes the "beats a frozen frontier model" advantages as **falsifiable hypotheses with a measurement protocol**, not as benchmark results. The language-model **benchmarking harness** those metrics need (held-out perplexity, bits-per-token, accuracy, throughput, model A/B) now ships in the engine (`packages/memory-engine/src/bench/`) and on-device in the Studio, so the protocol is an instrument away from numbers, not a skeleton.
- **[`PEER-REVIEW.md`](publication/evermind/PEER-REVIEW.md)** — an adversarial scientific referee report on both the paper *and this implementation*, grounded in `file:line` evidence. It is candid about where the shipped code is first-generation: notably that recall is an `O(N)` scan with no ANN index, that the "stable subject key" above is **caller-supplied and not yet canonicalized** (so the single-incumbent guarantee currently rests on an unenforced precondition), and that the MCP HTTP surface lacks tenant isolation. These findings are tracked as `EVM-1…EVM-8` in the Builderforce.ai roadmap's Consolidated Gap Register. Those Major items have since been resolved in the v2026.6.34 hardening (HNSW ANN index, a subject-key canonicalizer inside `commit()`, MCP tenant isolation, fenced recall, a forgetting guard); see the resolution addendum at the top of that review.
- **[`SUBMISSION.md`](publication/evermind/SUBMISSION.md)** — venue guide and the TechRxiv/arXiv submission kit.

Read the review before depending on any single guarantee in the report at production scale.

## Develop

```bash
pnpm install          # links workspace packages; memory-engine auto-builds via prepare
pnpm build            # builds memory-engine, then memory (order matters — runtime needs core's .d.ts)
pnpm test             # full suite across engine (jest) + runtime (jest, incl. cognition) + mcp (node:test)
pnpm bench:startup    # after pnpm build, measure local MCP backend startup with synthetic facts
node --expose-gc scripts/similar-pairs.bench.mjs   # ten most similar pairs in a synthetic index
node scripts/file-transaction.bench.mjs            # 5,000 journaled overwrites, no disk I/O
node scripts/node-storage.bench.mjs                # 40 durable writes from two adapters, then recovery
pnpm --filter @seanhogg/builderforce-memory-engine bench:adapt   # cost of one learning step
pnpm performance:check ../Builderforce.ai # after pnpm build, use shared Agent Tools on Node 24+
pnpm lint
```

`@seanhogg/builderforce-memory` consumes `@seanhogg/builderforce-memory-engine` via the pnpm `workspace:^` protocol; on publish, pnpm rewrites it to a real `^<version>` range.

## Release

`memory` and `memory-mcp` version in lockstep (`YYYY.M.D[-beta.N]`); `memory-engine` is versioned on its own and bumped only when the engine changes.

1. Bump the two runtime package versions together and update their changelogs. Bump the engine separately when its code changes. The private workspace root is not published.
2. Refresh the MCP Registry manifest and the Claude plugin with `pnpm registry:sync` and `pnpm plugin:build` after the workspace build. Check the release with `pnpm release:check`.
3. Push the reviewed commit to `main`. The [release workflow](.github/workflows/release.yml) checks the distribution artifacts and tests the packages, then publishes new versions in order, engine first, memory second and MCP last. pnpm converts the `workspace:^` references to version ranges.
4. CI creates the tag from the memory version. For a new MCP release it waits for the npm package to become visible before publishing the registry entry.

## Migration / redirect plan for the old packages

This monorepo consolidates two packages that previously lived in separate repos (`mambacode.js` and `ssmjs`) whose names described the *technique* rather than the *role*. They are renamed and unified here so that "what they do" is legible: they are BuilderForce Memory.

| Old package | New package |
|---|---|
| `@seanhogg/mambacode.js` | `@seanhogg/builderforce-memory-engine` |
| `@seanhogg/ssmjs` | `@seanhogg/builderforce-memory` |

The old packages (`@seanhogg/mambacode.js`, `@seanhogg/ssmjs`) are superseded. To migrate consumers cleanly:

1. **Publish the new scope** from this repo (`@seanhogg/builderforce-memory-engine`, `@seanhogg/builderforce-memory`).
2. **Deprecate the old names** pointing at the new scope:
   ```bash
   npm deprecate "@seanhogg/mambacode.js" "Moved to @seanhogg/builderforce-memory-engine"
   npm deprecate "@seanhogg/ssmjs"        "Moved to @seanhogg/builderforce-memory"
   ```
3. **Update consumers' imports**:
   - `@seanhogg/mambacode.js` → `@seanhogg/builderforce-memory-engine`
   - `@seanhogg/ssmjs`        → `@seanhogg/builderforce-memory`
   The primary in-repo consumer to update is the BuilderForce.ai agent-runtime (which loads the SSM as BuilderForce Models — generation plus write-through memory).
4. The old `SeanHogg/mambacodejs` and `SeanHogg/SSMjs` repos can be archived once consumers are cut over. Full git history from both was preserved into this repo via subtree merge — no history was lost.

## Consolidated Gap Register

Open items. Finished ones are in [docs/history.md](docs/history.md).

- **Lint not enforced in CI and likely dirty.** CI runs build + test only. The two packages had divergent ESLint setups (runtime had `@typescript-eslint`, engine did not) now unified into one root config; `pnpm lint` has not been run to green and is absent from the CI gate. Closing this makes lint a real signal instead of decoration.
- **`tsconfig` not wired for project references / incremental.** Root `tsconfig.json` lists references but the packages aren't `composite: true`, so `tsc -b` incremental builds and editor cross-package go-to-def rely on the built `dist` rather than source. Making the packages composite would speed builds and tighten editor UX.
- **README claims unverified at runtime.** The "browser-trained SSM → exported model → pushed to agent as BuilderForce Models (the model itself, generation + write-through memory)" loop is documented as the product strategy but there is no end-to-end test in this repo exercising export→load→generate/recall across the two packages. An integration test would convert the narrative into a guarantee.
- **Coverage excludes the WebGPU session layer (`src/session/**`) and barrels (`src/**/index.ts`).** `pnpm test:coverage` enforces global thresholds of 90% statements, 85% branches, 95% functions and 92% lines, but `collectCoverageFrom` skips `src/session/**` — `MambaSession`, the WGSL/WebGPU `complete`/`completeStream`/`evaluate`/`embed` orchestration, `streaming.ts` sampling, `presets.ts`, and IDB weight `persistence.ts`. These bind to `@seanhogg/builderforce-memory-engine` + a GPU and can't be unit-tested without a WebGPU/`MambaModel` mock harness. Closing this = a GPU-or-mock integration harness that drives `MambaSession` end-to-end (also closes the unverified export→load→recall loop noted above). Until then the engine boundary is covered only by the build + the consumers' own tests.
- **`@seanhogg/builderforce-memory-mcp` zod peer skew (v3 vs v4).** The MCP package now pins `zod@^4.6.7` in `dependencies`, matching the `zod@^4` that `@anthropic-ai/claude-agent-sdk@0.3.163` requires. Remaining: re-verify the SDK transport (`src/transports/sdk.ts`) and the MCP SDK `registerTool` tool shapes against v4-only schema behaviour, then drop this note.
- **`memory-mcp` tests: unit + transport suites exist; no stdio round-trip yet.** `pnpm --filter @seanhogg/builderforce-memory-mcp test` builds and runs the node:test suites in `packages/memory-mcp/tests/` (`install`, `tools`, `http`, `compaction`, `recall-method`, `experience`, `lossless`) — installer/hook generation, gateway tools, HTTP auth + tenancy, compaction and snapshot freshness, ranker reporting + CPU embedding, experience, and lossless compaction / restore / backups / the memory-file resolver. Residual: no MCP stdio-handshake integration test, and `buildMemoryTools` top-K / truncation caps are exercised only indirectly.
- **`memory-mcp` HTTP transport: tenant isolation is implemented; the remote store and read-through cache are open.** `createMemoryHttpHandler` resolves the bearer token to that tenant's own backend (`tenants` map or `resolveBackend`), compares tokens in constant time and applies an optional per-tenant rate limit, so one token cannot read another tenant's facts. What remains is the networked builderforce.ai memory backend (next item) and a `getOrSetCached` read-through cache on recall.
- **No remote builderforce.ai memory backend yet.** `MemoryBackend` is the seam for "coordination flows through builderforce.ai", but only the local `MemoryStoreBackend` (per-process IndexedDB) ships. Cross-product/cross-machine shared memory needs a networked adapter implementing `recall/get/recallByTag/remember/forget` against builderforce.ai. Closing = build the remote read/write API + a `RemoteMemoryBackend` adapter; the tools and all three transports already consume it unchanged.
- **agent-runtime should consume `@seanhogg/builderforce-memory-mcp` instead of hand-rolling memory exposure.** `Builderforce.ai/agent-runtime/src/infra/ssm-memory-service.ts` wraps `MemoryStore` with its own `remember`/`recallSimilar` and would separately need to surface those to its own Claude Agent SDK loop. The in-process SDK transport (`createMemoryMcpServer`, passing `ssmMemoryService.runtime` as the embedding backend) is the canonical seam for that. Closing = refactor agent-runtime to depend on this package, removing the parallel wrapper — a DRY consolidation, deferred as a cross-repo change out of scope for shipping the package.
- **Facts share the cached system block, so any fact write busts the prefix.** Prompt caching now marks `System + Facts` as one ephemeral block. A fact update invalidates the whole cached prefix on the next turn. Acceptable (facts change slowly), but splitting the system prompt and the fact block into two `cache_control` breakpoints would let the static system prompt stay cached across fact writes. Deferred.
- **OpenAI/Fetch bridges rely on provider-side auto-caching, not an explicit marker.** Only `AnthropicBridge` emits `cache_control`; OpenAI-compatible endpoints cache prefixes automatically when the stable system message comes first (it now does, via the runtime `system` split). No marker API exists to assert it — undocumented and unverifiable from this side. Note in bridge docs.
- **Web `SemanticCache`: browser smoke test and L2 endpoint wiring are open.** The L1 cache ships; see the "own agents" entry in [docs/history.md](docs/history.md).

## License

MIT © 2026 Sean Hogg. You may use, change and sell this code.

- **If you use the code, attribution is required.** Any copy, or substantial part of it, must keep the copyright notice and permission notice in [LICENSE](./LICENSE).
- **If you read it and build on its ideas, please credit it** with a link to this project.

[NOTICE.md](./NOTICE.md) has the wording to paste, and credits the work by others that we use.
