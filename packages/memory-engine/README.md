# @seanhogg/builderforce-memory-engine

> BuilderForce Memory — **engine layer**. On-device models for JavaScript: WebGPU Mamba-1/2/3 and hybrid models, the CPU `EvermindLM`, training, import and export. *(Successor to the git-only `mambacode.js` engine, which was never published to npm.)*

[![npm](https://img.shields.io/npm/v/@seanhogg/builderforce-memory-engine)](https://www.npmjs.com/package/@seanhogg/builderforce-memory-engine)
[![license](https://img.shields.io/badge/license-MIT-blue)](./LICENSE)

`@seanhogg/builderforce-memory-engine` is a **TypeScript-first** library that brings the Mamba family of State Space Models to the browser via WebGPU. It ships **Mamba-2** (SSD), **Mamba-3** (complex-valued MIMO + ET discretisation), and **hybrid attention** layers, while remaining fully backward-compatible with Mamba-1 checkpoints. It is the zero-runtime-dep engine consumed by [`@seanhogg/builderforce-memory`](../memory) (the runtime layer).

## Where this fits
Part of BuilderForce's **Idea → Make → Run → Measure → Reach** method ([definitions](https://github.com/SeanHogg/Builderforce.ai/blob/main/docs/specs/README.md)). This package serves **every stage**: the SSM engine that powers BuilderForce model memory and local inference.

> **Technical report & peer review.** The kernels and discretisations here are specified mathematically in the BuilderForce Models technical report ([`../../publication/evermind/`](../../publication/evermind)). Its adversarial [`PEER-REVIEW.md`](../../publication/evermind/PEER-REVIEW.md) flags engine-level items worth knowing before depending on them at scale: the "parallel" selective scan walks tiles sequentially, the Mamba-3 kernel's `softplus` is the unstable `log(1+exp(v))` form, and GPU storage buffers are allocated per call. Tracked as `EVM-1/EVM-8`. Several of these were addressed in the v2026.6.33–v2026.6.35 hardening (e.g. stable softplus); the engine also now ships a benchmarking harness (`src/bench/`). See the resolution addendum in [`PEER-REVIEW.md`](../../publication/evermind/PEER-REVIEW.md).

---

## What is in the engine

| Group | Main exports |
|---|---|
| Mamba and hybrid models (WebGPU) | `HybridMambaModel`, `MambaModel`, `Mamba1Block`, `Mamba2Block`, `Mamba3Block`, `AttentionBlock` |
| BuilderForce language model (CPU) | `EvermindLM`, `EvermindLMTrainer`, and `EvermindTextEmbedder` for embeddings without a GPU |
| Mixture of experts | `SharedExpertMoE`, `MoETrainer` |
| Training | `MambaTrainer`, `LoRAAdapter`, `EvermindLMLoRA`, `quantizeBase` (QLoRA), `DynamicLossScaler` (mixed precision) |
| Model packages and federated learning | `EvermindModelPackage`, `adaptAndDiff`, `mergeCheckpointDiffs`. See [BuilderForce model learning pipeline](#builderforce-model-learning-pipeline) |
| Export | `exportEvermind`, `exportSafetensors`, `exportOnnx`, `exportGguf` |
| Import | `importEvermind`, `safetensorsToTensors`, and `portForeignMamba` for Mamba, Falcon Mamba and Codestral Mamba weights |
| Image and video codecs | `ImageRVQCodec`, `VideoRVQCodec`, `MultimodalVocab`, `generateImage`, `generateVideo` |
| Limbic (affect) model | `LimbicModel`, `LimbicTrainer`, `compileLimbicState` |
| Experience | Recorded demonstrations compiled into reusable procedures (Train Once), with schedules and approvals |
| ML task catalog | Small models for bounded questions, run without a GPU or an LLM call. See the [catalog](../../docs/ml-task-catalog.md) |
| Benchmarking | `benchmarkModel`, `compareModels`, `trainAndBenchmark`. See [Benchmarking](#benchmarking) |

### Entry points

| Import | What it is |
|---|---|
| `@seanhogg/builderforce-memory-engine` | Everything above |
| `…/device` | Device checks: `probeWebGpuAdapter`, `requestWebGpuDevice`, `probeWebNn`, `detectWasmSimd`, `probeRuntimeCapabilities` |
| `…/limbic` | The affect rules without the model or the GPU code |
| `…/ml/classical` | Classical models: k-NN, naive Bayes, logistic and linear regression, k-means, gradient boosting, isolation forest, anomaly detection |
| `…/ml/tasks/check-scheduler` | `CHECK_SCHEDULER_TASK`: decides whether a change needs a benchmark, diff-coverage or mutation run |

Mamba-1 checkpoints load unchanged. `MambaBlock` is a deprecated alias of `Mamba1Block`.

### Incremental CPU replay

Use `createMamba1Checkpoint` with a verified, trained Mamba-1 checkpoint and its tokenizer.
The host authenticates the tenant and project, binds each stream to a revision, and supplies
the matching token IDs. Open a new session on project, stream, tokenizer or checkpoint changes.

```ts
import { createMamba1Checkpoint } from '@seanhogg/builderforce-memory-engine';

const checkpoint = createMamba1Checkpoint(modelRevision, dimensions, trainedWeights);
const scope = { tenant, project, stream, modelRevision };
const session = checkpoint.open(scope);
const firstLogits = session.advance(scope, promptIds);
const nextLogits = session.advance(scope, followUpIds);
session.reset(scope);
```

Use at most `checkpoint.maxPositions` token positions per call across all lanes. This value
is at most 64 and decreases for larger models to budget 32 MiB for one block’s active typed
arrays plus embedding lookup, final normalization and logits. Retained state, checkpoint tensors
and any arrays awaiting garbage collection count separately. For a batch, pass the lane count to
`open(scope, batch)` and keep lane order fixed. Each call accepts a rectangular batch-major chunk
and returns batch-major logits. The checkpoint copies its tensors once. Each active session retains
`4 × batch × numLayers × dInner × (dConv - 1 + dState)` bytes in state buffers, independent of the
history length. This excludes checkpoint weights, JavaScript objects, transient activations and logits.
Budget for one complete copy of the checkpoint tensors in addition to the caller’s original
weights. Per chunk, the reference CPU kernel still computes three scan arrays of
`batch × chunkLength × dInner × dState` floats per layer and returns
`batch × chunkLength × vocabSize` logits. Use smaller chunks to reduce temporary allocations.
The session has no persistence and makes no changes to project facts or retrieval. Keep the original
evidence available for citations and replay.

---

## Key Features

| Feature | Detail |
|---|---|
| **TypeScript-first** | Full type declarations shipped with the package |
| **Plain JS compatible** | Import the compiled `dist/` in any JavaScript project |
| **SSM variants** | Mamba-1 (S6), Mamba-2 (SSD), Mamba-3 (complex MIMO+ET) |
| **Hybrid models** | Jamba/Zamba-style mixed SSM + attention schedules |
| **Hardware target** | WebGPU (WGSL) — Chrome 113+, Edge 113+, Firefox Nightly |
| **No heavy frameworks** | Zero TensorFlow.js / Transformers.js dependencies |
| **On-device training** | Tape-based autograd + AdamW GPU optimizer |
| **Quantization** | FP16 and Int8 helpers, per tensor or per channel |
| **Tokenizer** | Browser-side BPE (Qwen2.5-Coder compatible) |
| **WSLA mode** | Fast-adapt: trains only the selective projection rows |
| **Benchmarking** | Held-out perplexity, bits-per-token, top-1/top-k accuracy, throughput + model A/B |

---

## Benchmarking

`src/bench/` measures a trained model on held-out data — the question the "beats a frozen LLM" thesis rests on: *how good is this model?* It scores any object exposing `forward(tokens) => { logits }` (the engine's `EvermindLM` satisfies it directly), and is dependency-free.

```ts
import { benchmarkModel, compareModels, trainAndBenchmark } from '@seanhogg/builderforce-memory-engine';

// Score a model on held-out token sequences
const report = benchmarkModel(model, heldOutSequences);
// → { perplexity, bitsPerToken, top1Accuracy, topKAccuracy, tokensPerSecond, ... }

// A/B two checkpoints (lower perplexity wins)
const cmp = compareModels(candidate, baseline, heldOutSequences);
console.log(cmp.summary); // "Candidate wins: 8.3% lower perplexity (…)"

// One-call build + score from raw text (enforced held-out split)
const result = trainAndBenchmark(corpus, { epochs: 30, heldOutRatio: 0.25 });
```

Metrics: held-out perplexity, bits-per-token, top-1/top-k next-token accuracy, and forward throughput. 14 unit tests in `tests/bench.test.ts`. This is the measurement instrument behind the BuilderForce Models technical report's H2/H3 hypotheses, and it drives the Studio's on-device benchmark scorecard.

### Adaptation cost

The time to fit a private copy of a model on one contribution (one epoch, no skipping).
Measured 2026-12-29 on an Intel Core Ultra 7 165H, Windows 11, Node 26.13.1.

| Window (tokens) | Positions | Per adaptation | Per 1,000 positions |
|---:|---:|---:|---:|
| 32 | 2,304 | 41 ms (41–43) | 72 ms |
| 64 (production setting) | 2,312 | 38 ms (37–38) | 65 ms |
| 128 | 2,312 | 36 ms (35–38) | 62 ms |

This is a small model on the CPU: `dModel` 32, 2 layers, hidden size 48, 42,336
parameters. Positions cover four adaptations and do not depend on hardware, so compare
those across machines. Times are medians of five passes, with the range in brackets.
The command below runs a larger grid that includes these rows.

```bash
pnpm --filter @seanhogg/builderforce-memory-engine bench:adapt
```

No held-out quality score is published yet. Full results are in the
[performance review](../../docs/performance-review.md#current-results-2026-12-29).

---

## BuilderForce model learning pipeline

`src/evermind/` is the engine half of the model module. Every learner that contributes to a shared BuilderForce model runs the same code:

| Export | What it does |
|---|---|
| `EvermindModelPackage` | The portable `.evermind` artifact (manifest, checkpoint, integrity, optional tokenizer and codec). |
| `adaptAndDiff(pkg, tokenizer, text)` | Fits a private copy of a version on some text and returns the sparse diff, final loss and window count. |
| `parseDeltaLearnPayload` / `buildDeltaLearnPayload` / `decodeDeltaPayload` | The wire contract of a pushed weight delta, including the `MAX_DELTA_B64_CHARS` cap. |
| `deltaUnusableReason(delta, base)` | Structural check a delta must pass before it may join a merge batch. |
| `mergeCheckpointDiffs(base, diffs, weights?)` | FedAvg-over-contributors merge of element-granular deltas. |
| `meanEvalLoss` | Forward-only pre/post-merge regression check. |
| `bytesToBase64` / `base64ToBytes` | Isomorphic binary codec used by the wire contract. |

## Installation

```bash
npm install @seanhogg/builderforce-memory-engine
```

Build from source:

```bash
npm run build   # compiles TypeScript → dist/
```

---

## Quick Start

### Mamba-1 (backward-compatible, unchanged)

```ts
import { MambaModel, MambaTrainer, BPETokenizer, initWebGPU } from '@seanhogg/builderforce-memory-engine';

const { device } = await initWebGPU();
const tokenizer  = new BPETokenizer();
await tokenizer.load('/vocab.json', '/merges.txt');

const model = new MambaModel(device, {
  vocabSize : tokenizer.vocabSize,
  dModel    : 512,
  numLayers : 8,
});

await model.loadWeights(await (await fetch('/checkpoint.bin')).arrayBuffer());
const ids = await model.generate(tokenizer.encode('function add('), 200);
console.log(tokenizer.decode(ids));
```

### Mamba-2 (SSD)

```ts
import { HybridMambaModel } from '@seanhogg/builderforce-memory-engine';

const model = new HybridMambaModel(device, {
  vocabSize : tokenizer.vocabSize,
  dModel    : 512,
  numLayers : 8,
  nHeads    : 8,
  layers    : Array(8).fill({ type: 'mamba2' }),
});
```

### Mamba-3 (complex states)

```ts
const model = new HybridMambaModel(device, {
  vocabSize : tokenizer.vocabSize,
  dModel    : 512,
  numLayers : 8,
  nHeads    : 8,
  layers    : Array(8).fill({ type: 'mamba3' }),
});
```

### Hybrid (Jamba-style: every 4th layer is attention)

```ts
const model = new HybridMambaModel(device, {
  vocabSize : tokenizer.vocabSize,
  dModel    : 512,
  numLayers : 12,
  nHeads    : 8,
  layers    : Array.from({ length: 12 }, (_, i) => ({
    type: i % 4 === 3 ? 'attention' : 'mamba2',
  })),
});
```

---

## Architecture Reference

### Mamba-1 Block (S6)

```
Input (B, L, D)
  └─ RMSNorm
  └─ in_proj → x, z (gate)
                x → conv1d → SiLU → x_proj → Δ, B, C
                                              Δ → dt_proj → softplus
                                              Selective Scan S6
                                              h_t = Ā·h_{t-1} + B̄·x_t
                                              y_t = C·h_t + D·x_t
  └─ y * SiLU(z)
  └─ out_proj + residual
```

### Mamba-2 Block (SSD)

```
Input (B, L, D)
  └─ RMSNorm
  └─ in_proj → [x (D_inner), B (G·N), C (G·N), dt (H)]
               conv1d over x, B, C (fused)
               SSD scan: A_bar = exp(-softplus(A) · softplus(dt))
                          h_t = A_bar · h_{t-1} + B · x_t
                          y_t = C · h_t
  └─ inner RMSNorm
  └─ out_proj + residual
```

### Mamba-3 Block (complex MIMO, ET)

```
Input (B, L, D)
  └─ Same structure as Mamba-2 but:
     • A ∈ ℂ (log|A|, arg(A)) per head
     • A_bar = exp(Δ·A)  [complex]
     • B_bar = (A_bar − 1)·A⁻¹·B  [ET, exact]
     • h_t ∈ ℂ^(N/2), y_t = Re(C·h_t)
```

### AttentionBlock (causal MHA)

```
Input (B, L, D)
  └─ RMSNorm
  └─ wQKV → Q, K, V (B, L, H, d_head)
  └─ scores = Q·Kᵀ / √d_head  (causal mask)
  └─ softmax → weighted V sum
  └─ concat heads → wO + residual
  [optional FFN sublayer]
```

---

## File Structure

```
src/
├── index.ts      Public API
├── bench/        Perplexity, accuracy, throughput, model comparison
├── codec/        Image and video codecs, multimodal vocabulary
├── device/       WebGPU, WebNN and WASM checks
├── evermind/     Model package, adaptation, delta wire format, merge
├── experience/   Demonstrations, procedures, runs, schedules
├── export/       safetensors, ONNX, GGUF
├── import/       safetensors and other Mamba-family weights
├── kernels/      WGSL shaders
├── limbic/       Affect rules, model and trainer
├── lm/           EvermindLM and its text embedder
├── ml/           Task catalog, runner, trainer, classical models
├── model/        Mamba-1/2/3 and attention blocks, hybrid model
├── moe/          Mixture of experts
├── optim/        AdamW
├── tokenizer/    BPE tokenizer
├── training/     Autograd, trainer, LoRA, mixed precision, CPU gradients
└── utils/        GPU buffers, quantization, checkpoint deltas, CRC, RNG

tools/            Command-line and browser tools (below)
tests/            Unit tests
docs/             Getting started, API reference, weight lifecycle, design notes
```

---

## Tools

The `tools/` directory contains model-building and checkpoint utilities that operate at the engine level. These are **not part of the public API** — they are for authors who want to build, pretrain, or convert model weights.

### `tools/generate-bin.js` — Generate a blank MBJS checkpoint

Creates a properly-shaped MBJS v2 `.bin` file with randomly initialised weights. Useful as a starting point before pretraining.

```bash
node tools/generate-bin.js                        # nano → model.bin
node tools/generate-bin.js --size small           # small preset
node tools/generate-bin.js --size nano --out my.bin
```

The weights are **not pretrained** — use `pretrain.html` to run language-model training.

### `tools/pretrain.html` — Browser pretraining UI

In-browser training loop over a text corpus. Requires a WebGPU-capable browser.

```bash
npm run build
npm run serve
# Open http://localhost:3000/tools/pretrain.html
# Load a corpus (e.g. TinyStories), configure size/epochs, click Start Training
# Download the resulting .bin checkpoint
```

### `tools/convert.html` — HuggingFace → MBJS converter

Converts `state-spaces/mamba` safetensors checkpoints to MBJS format.

```bash
# Open http://localhost:3000/tools/convert.html
# Drop model.safetensors from huggingface.co/state-spaces/mamba-130m
# Download converted .bin
```

---

## WGSL Kernels

| Kernel file | Entry points | Used by |
|---|---|---|
| `selective_scan.ts` | `forward_scan`, `forward_reduce`, `selective_scan_backward` | Mamba-1 |
| `ssd.ts` | `ssd_chunk_forward`, `ssd_chunk_backward` | Mamba-2 |
| `complex_ssd.ts` | `complex_ssd_forward`, `complex_ssd_backward` | Mamba-3 |
| `attention.ts` | `attention_forward`, `attention_value`, `attention_backward` | Attention |
| `conv1d.ts` | `conv1d_forward`, `conv1d_backward_dx`, `conv1d_backward_dw` | All SSM |
| `linear_projection.ts` | `linear_forward`, `linear_backward_dX`, `linear_backward_dW` | All layers |
| `activations.ts` | `silu_forward`, `rmsnorm_forward`, `softmax_forward_simple` | All layers |
| `weight_update.ts` | `adamw_update`, `grad_norm_reduce`, `grad_clip_scale` | Training |

---

## MBJS Binary Format

### Version 1 (legacy, still readable)

```
[0..3]   magic   = 0x4D424A53 ('MBJS')
[4..7]   version = 1
[8..11]  nParams : uint32
[12 ..]  numel[i] : uint32  (×nParams)
[data]   float32 values
```

### Version 2 (written by default from v2.0.0)

```
[0..3]   magic   = 0x4D424A53
[4..7]   version = 2
[8..11]  nLayers : uint32
[12 ..]  layerType[i] : uint8  (0=mamba1, 1=mamba2, 2=mamba3, 3=attention)
[pad]    aligned to 4 bytes
[next4]  nParams : uint32
[next..]  numel[i] : uint32  (×nParams)
[data]   float32 values
```

Version 1 files are loaded transparently — all layers assumed `mamba1`.

---

## Migration from v1.x

```ts
// v1.x — no change needed (mamba1 default is preserved)
const model = new MambaModel(device, config);

// v2.x — opt into Mamba-2
const model = new HybridMambaModel(device, { ...config, layers: Array(8).fill({ type: 'mamba2' }) });

// v2.x — MambaBlock is a deprecated alias for Mamba1Block; both still work
import { MambaBlock, Mamba1Block } from '@seanhogg/builderforce-memory-engine';
```

---

## Testing

```bash
npm test        # unit tests (no GPU required)
npm run build   # compile TypeScript → dist/
npm run lint    # ESLint
```

---

## Browser Compatibility

| Browser | Version | Status |
|---|---|---|
| Chrome | 113+ | ✅ Supported |
| Edge | 113+ | ✅ Supported |
| Firefox | Nightly | ✅ (flag: `dom.webgpu.enabled`) |
| Safari | 18+ | ⚠️ Partial |
| Node.js | 18+ | ⚠️ Needs a WebGPU adapter (for example the `webgpu` package); see the Node.js section of the [runtime README](../memory/README.md) |

---

## Acknowledgements

- **Mamba-3** — Lahoti et al., *Mamba-3: Improved Sequence Modeling using State Space Principles* (arXiv 2603.15569, ICLR 2026)
- **Mamba-2** — Dao & Gu, *Transformers are SSMs* (arXiv 2405.21060, 2024)
- **Mamba-1** — Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (arXiv 2312.00752, 2023)

---

## Professional Platform

**Want managed infrastructure for your SSM models?**

[**Builderforce.ai**](https://builderforce.ai) is the professional enterprise platform built on this engine. It provides:

- **In-browser LoRA training** — fine-tune up to 2B-parameter models on instruction datasets using the engine's WebGPU kernels, entirely client-side
- **Hybrid Local Brain** — the Mamba State Engine runs a selective scan alongside Transformers.js inference for persistent agent memory, powered by these WGSL kernels
- **Dataset generation** — LLM-assisted JSONL instruction dataset creation with streaming progress
- **Workforce Registry** — publish trained models as specialist AI agents; discoverable and hirable by the community
- **Agent portability** — `AgentPackage` bundles the LoRA adapter, `MambaStateSnapshot`, and agent profile into a single portable JSON artifact
- **BuilderForce Agents mesh** — trained agents deploy as self-hosted coding agents via [BuilderForce Agents](https://builderforce.ai), orchestrated from Builderforce

Use this engine to build and experiment locally. Use Builderforce.ai to deploy, manage, and share at scale.

```
@seanhogg/builderforce-memory-engine (WebGPU kernels)
      ↓
@seanhogg/builderforce-memory (session API + runtime + memory)
      ↓
 Builderforce.ai (enterprise IDE + training + registry)
      ↓
   BuilderForce Agents (self-hosted agent mesh)
```

---

## License

MIT © 2026 Sean Hogg. You may use, change and sell this code.

- **If you use the code, attribution is required.** Any copy, or substantial part of it, must keep the copyright notice and permission notice in [LICENSE](./LICENSE).
- **If you read it and build on its ideas, please credit it** with a link to this project.

[NOTICE.md](./NOTICE.md) has the wording to paste, and credits the work by others that we use.
