# ML task catalog — non-LLM learning for BuilderForce Models

| | |
|---|---|
| Status | Approved 2026-10-20 — building |
| Package | `packages/memory-engine` (new `src/ml/`) |
| Why here | The private BuilderForce model, its facts, experience and training already live in this repo; BuilderForce Desktop (`builderforce-inference/crates/bf-memory`) "keeps nothing of BuilderForce Models itself". |

## 1. The goal

Make BuilderForce Models better at learning on the person's own machine, without a GPU and
without an LLM call, by giving it small, purpose-built models for bounded questions:

- **What to learn from.** Score, de-duplicate and filter the experience corpus before
  `adaptAndDiff` fits a private copy, so the locally trained model learns from good,
  varied examples instead of every transcript.
- **What happened.** Classify turns and runs (task kind, outcome, intent), detect
  anomalies (a run that cost or failed far outside its normal range), and cluster
  similar episodes into one procedure.
- **What will happen.** Predict whether a turn will succeed on a given local model, so
  the Hybrid router keeps a turn local when it can and sends it to the cloud when it
  can't (Builderforce.ai consumes this).

## 2. What already exists, and what this extracts

| Piece | Where | Role in the catalog |
|---|---|---|
| `EvermindTextEmbedder` | `lm/text_embedder.ts` | Text → vector on the CPU; the feature extractor for every text task. No GPU, no network. |
| `LimbicModel` + `LimbicTrainer` | `limbic/` | **The pattern to extract**: a small head over an experience embedding, trained locally with AdamW on the GPU when there is one and on the CPU otherwise. Affect regression becomes the catalog's first registered task — not a second copy beside it. |
| `cpu_ops`, `autograd`, AdamW | `training/` | The training math the heads reuse. |
| `experience/corpus.ts` | `experience/` | Renders episodes and runs as text — the input to every experience task. |
| `adaptAndDiff`, `meanEvalLoss` | `evermind/` | The ONE training recipe; the catalog feeds it curated data, and never adds a second recipe. |

## 3. Contract

```ts
/** One bounded question Evermind can answer without an LLM. DATA, not a class tree. */
export interface MlTask<I, O> {
  kind: MlTaskKind;                 // 'classify' | 'regress' | 'cluster' | 'anomaly' | 'rank'
  id: string;                       // 'experience.quality', 'limbic.affect', 'run.local-success', …
  features: FeatureSpec<I>;         // how an input becomes a vector (embedder, numeric fields, both)
  engines: readonly MlEngineRef[];  // in preference order, filtered by the inference mode
  train?: TrainSpec;                // absent = rule-based or pre-trained only
  output: OutputSpec<O>;            // label set / range / cluster id, + calibrated confidence
}

export type MlEngineRef =
  | { tier: 'local'; engine: 'classical'; algorithm: ClassicalAlgorithm }   // pure TS, everywhere
  | { tier: 'local'; engine: 'head'; head: 'mlp' | 'linear' }               // LimbicModel-style head
  | { tier: 'local'; engine: 'onnx'; model: string }                        // transformers.js, WASM CPU or WebGPU
  | { tier: 'cloud'; engine: 'workers-ai'; model: string };                 // e.g. @cf/baai/bge-m3

export type ClassicalAlgorithm =
  | 'knn' | 'naive-bayes' | 'logistic' | 'linear' | 'kmeans'
  | 'robust-z' | 'ewma' | 'anomaly-composite'   // robust-z + EWMA as ONE fitted engine
  | 'isolation-forest' | 'gbm-small';
```

- **One registry** (`ml/registry.ts`), keyed by `id`. A new task is a new row, not a
  new module. `limbic.affect` is registered by `limbic/` itself.
- **One runner** (`ml/run.ts`): `runMlTask(id, input, ctx)` picks the first engine the
  inference mode allows (Local only: local tiers only; Hybrid: local then cloud;
  Specific: the named engine), returns `{ output, confidence, engine }`, and records
  the decision for eval.
- **One trainer seam** (`ml/train.ts`): heads train through the extracted
  `LimbicTrainer` logic (renamed `HeadTrainer`, with `LimbicTrainer` a thin
  registration over it); classical models fit in closed form or by small iteration.
  Trained state is stored with the BuilderForce model package (`evermind/package.ts` manifest
  gains `mlHeads`), so it travels with the person's model and merges like it.
- **Pure and portable**: no `vscode`, no DOM, no network in `ml/`; a cloud engine is
  a port the host supplies (Builderforce.ai passes its gateway client).

## 4. First tasks (in order)

1. **`limbic.affect`** — register the existing affect head through the catalog (no
   behaviour change). This proves the extraction.
2. **`experience.quality`** (classify, kNN/logistic over embeddings + step and run
   counts) and **`experience.dedupe`** (cluster, cosine threshold) — applied in
   front of `adaptAndDiff` so local training sees curated, non-redundant examples.
   Measure with `meanEvalLoss` before/after on held-out experience.
   - The label is "most finished runs succeeded", so success/failure rates are NOT
     features (they would leak it). The task trains from 12 labelled procedures;
     below that it stays untrained and curation drops nothing for quality. kNN votes
     with k = min(5, ⌊√n⌋), so a small set never collapses to the class prior.
   - A procedure that has never run (`runs = 0`) is unscored, not bad: it is kept.
   - From `QUALITY_OBSERVED_MIN_RUNS` = 5 finished runs, curation uses the OBSERVED
     success rate (`succeeded / runs`) instead of the model — the label is then known.
     The model only scores procedures with 1–4 runs.
   - Scoring is leave-one-out: a procedure that is itself in the quality-training set
     is scored without its own example (`KnnModel.excluding`, matched by document id
     through `quality.trainedIds`), or the kNN would count it at similarity 1.
   - The quality-training set is bounded at `CURATION_KNOWN_LIMIT` = 200 scored
     procedures, newest first: the pending ones, then the most recently learned.
   - De-duplication compares each pending procedure with the batch AND with the
     most recently learned ones (`CURATION_KNOWN_LIMIT` = 200, one CPU embed each).
   - Opt-in. `curatePendingExperience` is the one host call (trains the quality task
     on the store's run outcomes, then curates); memory-mcp exposes it as
     `experience_train { curate: true }` (default false), embedding with the model
     being trained — the same loaded LM is then the first adaptation pass's copy
     (`AdaptOptions.lm`), not a second `loadLM()`.
   - A dropped procedure is not recorded as learned; it is recorded in the experience
     snapshot's `curated` map with status `curated_out` (reason, the id it duplicates
     or its score, and its finished-run count; `ExperienceStore.recordCuration`, built
     by `curationRecords`). Later curations skip it — reported as `alreadyDropped`,
     never re-embedded — while the verdict stands (`curationStands`): a duplicate
     while what it repeats is learned by the loaded model, a low-quality one until it
     has new runs. Learning, keeping or forgetting the procedure clears the verdict.
3. **`run.anomaly`** (ONE engine, `anomaly-composite`: robust-z + EWMA over cost,
   duration, tool-failure count, scored as the larger of the two) — flags runs to
   exclude from training and to surface as Insights. Both detectors floor each
   metric's scale PER METRIC at `RUN_ANOMALY_MIN_SCALE` (`minScale` takes one value or
   one per feature): each metric is divided by its own log reference, so one scalar
   meant ~2× on cost but ~4.5× on duration. Cost and duration floor at
   ln 3 / (3 · log1p(ref)) — ≈ 0.0530 (ref 1000 cents) and ≈ 0.0243 (ref 3.6e6 ms) —
   so from a constant history a ~3× jump flags (at EWMA's 3; robust z alone from
   ≈ 3.6×) and a 1.5× wobble does not. Tool failures keep 0.1: after a clean history
   one or two are normal and three or more flag.
4. **`run.local-success`** (logistic / small GBM over turn features + the local
   model's served context) — exported for the Hybrid router in Builderforce.ai.
5. Later, behind the ONNX engine: OCR and image labels for attachments, sentiment for
   feedback — each a row with a WASM-CPU engine first.

Head engines train through `HeadTrainer` (AdamW: `adamwUpdateInPlace` on the CPU,
`WEIGHT_UPDATE_WGSL` on the GPU). A non-finite gradient element (or one whose moments
would overflow f32) is skipped entirely — m, v and the weight keep their values, so the
next finite step trains it again; storing the NaN moment froze it forever. The skips are
counted (`HeadTrainer.skippedNonFinite` / `diverged`, and `MlTrainResult.skippedNonFinite`).

## 5. Not in scope

Training an LLM differently (`adaptAndDiff` stays the one recipe), server-side model
hosting, any task whose output is free text (that's the LLM's job).

## 6. Operator decisions (2026-10-20)

- **Trained heads federate.** A head's trained state is a diff like an LM delta: it rides
  the existing delta wire (`evermind/delta_wire.ts`) and merges by FedAvg
  (`evermind/merge.ts`), gated by `meanEvalLoss`-style held-out evaluation before and
  after the merge — no second merge path.
  - A delta names its target (`ml:<task>`; absent = the model). Every door parses
    with the target it merges into (`parseDeltaLearnPayload(raw, { target })`,
    default the model), so an ML-head diff can never reach the LM merge, where a
    matching `baseVersion` would let it overwrite the first floats of the LM weights.
  - The head gate fails closed: `mergeMlHeadDeltas` defaults `requireEval` to true,
    and a null or non-finite loss on either side is unscored, so a head with no
    supervised loss (anomaly, cluster) or an empty holdout is refused unless the
    caller passes `requireEval: false`.
- **`run.local-success` learns from the cloud.** In Hybrid, when a turn fell back to (or
  was also served by) the cloud, that outcome is a training label for the local-success
  predictor, alongside local signals.
