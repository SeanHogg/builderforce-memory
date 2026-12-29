# Memory comparison

What the main open-source agent memories offer, what this one offers, and what its retrieval measures on two public datasets. Researched and measured in December 2026.

## Features

| Feature | Offered by | Here |
|---|---|---|
| Old facts kept with validity periods; queries about a past time | Graphiti / Zep | `historyLimit`, `recallHistory`, `asOf`; the `memory_history` tool |
| Entity linking as a ranking signal, with related facts one hop away | Mem0, Hindsight, Graphiti, Cognee | `entityWeight`, off by default. Names are found by their shape, not by a model |
| Time-aware recall ("last week", "in March 2024") | Mem0, Hindsight | `timeAware`, on in the MCP server. English only |
| Recall by token budget | Hindsight | `maxTokens` |
| Facts extracted from a conversation | Mem0, Hindsight, Graphiti, Cognee | `extractFacts`, `rememberConversation`, with the LLM you choose |
| Answers from memory | Hindsight, Cognee | `reflect` |
| Public benchmark runs | Mem0, Hindsight, Cognee | `pnpm bench:recall` for retrieval, measured below. `pnpm bench:answers` for graded answers, only a 20-question trial so far |
| Hybrid search, diversity rerank, rerank hook, MCP server | Most | Yes |
| Memory blocks that are always in the prompt | Letta | Partly: [`WorkingMemory`](../packages/memory/README.md#short-term-workingmemorybrief-and-the-volatile-tail) |
| Graph database, dashboard, hosted service, neural reranker | Zep, Mem0, Hindsight | No. Basic use needs no server, database or API key |

Sources: [Mem0](https://github.com/mem0ai/mem0), [Graphiti](https://github.com/getzep/graphiti), [Hindsight](https://hindsight.ai/oss/developer/retrieval), [Letta](https://docs.letta.com/v1-sdk/memory/memory-blocks), [Cognee](https://github.com/topoteretes/cognee).

## Measured results

There are two kinds of score, and they must not be mixed:

- **Retrieval recall:** did the right session or turn come back in the top five? Measured below.
- **Answer accuracy:** did a model answer correctly from what came back? Mem0, Zep and Hindsight publish this one. Ours has only [a 20-question trial](#answer-accuracy).

Every retrieval row ranks by keyword (BM25) and importance, with no embedding model. LoCoMo is all 1,981 questions with labeled evidence, over single turns. LongMemEval is all 470 answerable questions of the S set, over whole sessions.

| Ranking | LoCoMo recall@5 | LoCoMo nDCG@5 | LongMemEval recall@5 | LongMemEval nDCG@5 |
|---|---:|---:|---:|---:|
| **`timeAware` + `contentTerms`, no decay (MCP default now)** | **0.528** | **0.432** | **0.926** | **0.896** |
| `contentTerms`, no decay | 0.510 | 0.416 | 0.927 | 0.896 |
| `timeAware`, no decay | 0.476 | 0.384 | 0.914 | 0.884 |
| Neither, no decay | 0.454 | 0.363 | 0.914 | 0.883 |
| Both + `entityWeight: 0.2`, no decay | 0.396 | 0.287 | 0.860 | 0.791 |
| `timeAware` + `contentTerms`, 90-day decay | 0.253 | 0.191 | 0.865 | 0.821 |
| 90-day decay alone (default up to 2026.10.116) | 0.106 | 0.077 | 0.829 | 0.783 |

### Against another project

[agentmemory](https://github.com/rohitg00/agentmemory/blob/HEAD/docs/benchmarks/2026-10-28-retrieval-evaluation.md) publishes the same metric on the same 470 questions and the same file, also with keywords only. It calls it fractional recall@5.

| System | LongMemEval recall@5 |
|---|---:|
| BuilderForce Memory, MCP default | 0.926 |
| agentmemory 0.9.31, BM25 | 0.917 |
| agentmemory's `grep` baseline | 0.808 |

Read the first two as level: the gap is under one point, and the two projects prepare the sessions differently. We did not run agentmemory ourselves.

### Why the recency decay is off

The MCP server used to halve a fact's score every 90 days. These conversations span months and ask about any point in them, so the decay hid most of the older answers. Turning it off doubled LoCoMo recall@5, from 0.253 to 0.528. It also helped the 72 `knowledge-update` questions of LongMemEval, from 0.736 to 0.993, although those count the outdated session as a right answer too.

What you give up: when a fact changes and the new version is saved under a **different key**, the outdated one now ranks level with it. Saving under the same key still replaces the old fact. If your old facts go stale, pass `ranking: { recencyHalfLifeDays: 90 }`.

### How the defaults were chosen

The rule was fixed before the runs, and no weight was tuned on the datasets. A signal must lose no more than 0.005 recall@5 or nDCG@5 on either dataset, gain at least 0.01 on one, and keep p95 latency within 1.5 times. Against the ranking without decay, `timeAware` and `contentTerms` passed, alone and together. `entityWeight` failed on quality.

### Latency

Median of three calls per question, 60 questions, with the rankings interleaved on one store. The machine was busy, so compare the rows, not the absolute times.

| Ranking | LoCoMo p95 | LongMemEval p95 |
|---|---:|---:|
| 90-day decay alone | 7.8 ms | 21.4 ms |
| MCP default now | 4.8 ms | 4.6 ms |

`contentTerms` keeps the terms of the current facts in memory, which is why it is faster. The first query after a start has to compute them.

## Answer accuracy

**No score of ours is comparable with the published ones yet: those runs need a paid model API.** `pnpm bench:answers` is ready to produce each score below.

What we have is a trial on a free model, run on 2026-12-29: **19 of 20 correct** (95% interval 76% to 99%). It used the `official` protocol on 20 LongMemEval questions sampled evenly from the 500, with `nvidia/nemotron-3-ultra-550b-a55b:free` on OpenRouter both answering and judging. It shows the whole path works against a real model. Do not set it beside the figures below: the sample is small, the model is different, and a model judged its own answers.

There is no single shared score, because each vendor picks its own prompts and models. So each row names a setup, and a score of ours belongs only beside the figure in its own row.

| Protocol | Dataset | Answer and judge model | Published by others | Ours |
|---|---|---|---|---|
| `official` | LongMemEval, 500 | `gpt-4o-2024-08-06` | [Zep](https://arxiv.org/abs/2501.13956) 71.2%, full history 60.2% ¹ | not measured |
| `official` | LongMemEval, 500 | GPT-OSS-120B | [Hindsight](https://arxiv.org/abs/2512.12818) 89.0% ² | not measured |
| `mem0` | LongMemEval, 500 | `gpt-5` | [Mem0](https://github.com/mem0ai/memory-benchmarks) 94.4% ³ | not measured |
| `mem0` | LoCoMo, 1,540 | `gpt-5` | Mem0 92.5% ³ | not measured |

1. Close, not identical: Zep answered with `gpt-4o-2024-11-20`.
2. The judge prompts have the official wording but let the judge reason first and end with `\boxed{yes}` or `\boxed{no}`. Hindsight also writes its answers with its own pipeline.
3. From Mem0's hosted platform, with up to 200 extracted memories per question. Their self-hosted version reaches 91.0% on LongMemEval with the same models. Mem0's prompts contain rules written for these benchmarks and tell the judge to lean towards "yes". Expect the same memory to score higher here than with `official`.

Zep's newer figures, [90.2% on LongMemEval and 94.7% on LoCoMo](https://www.getzep.com/research/memory-benchmarks/), use `gpt-5.4` to answer and judge with Zep's own grading. None of the setups here matches that, so do not set our scores beside them.

Settings fixed before any run: 10 sessions per LongMemEval question and 50 turns per LoCoMo question, with the MCP default ranking and no embeddings. An empty or cut-off answer counts as wrong and is reported separately. The vendors' scripts send cut-off answers to the judge, so ours can come out slightly lower. A failed request is an error, never a wrong answer, and an incomplete run writes no result.

## Reproduce

```sh
pnpm build
pnpm bench:recall --dataset locomo --download --limit 0 --check
pnpm bench:recall --dataset longmemeval --download --limit 0 --check
```

`--check` compares the scores with `scripts/baselines/`. The datasets are cached in `.bench-data/`, which git ignores; the LongMemEval file is 277 MB. To add rows with embeddings, pass `--embed-model <name>` with an OpenAI-compatible `--embed-url` (Ollama by default), or set `BUILDERFORCE_MEMORY_MODEL`. Embeddings have not been measured.

For answer accuracy, project the size first. This calls no model:

```sh
pnpm bench:answers --dataset longmemeval --protocol official --download --estimate
```

Then set `OPENAI_API_KEY`, and `BENCH_BASE_URL` for an endpoint other than OpenAI's, and run it. A run stops at the token limit; the same command with a higher limit continues it.

```sh
pnpm bench:answers --dataset longmemeval --protocol official --limit 20 --max-total-tokens 1000000
pnpm bench:answers --dataset longmemeval --protocol official --max-total-tokens 20000000 --write-result
pnpm bench:answers --dataset longmemeval --protocol official --answer-model openai/gpt-oss-120b --max-total-tokens 25000000 --write-result
pnpm bench:answers --dataset longmemeval --protocol mem0 --download --max-total-tokens 25000000 --write-result
pnpm bench:answers --dataset locomo --protocol mem0 --download --max-total-tokens 30000000 --write-result
```

To try it without paying, use a free OpenRouter model. Accounts without credit get 50 free requests a day, and each question takes two, so stay near 20 questions:

```sh
export BENCH_BASE_URL=https://openrouter.ai/api/v1 OPENAI_API_KEY=<your OpenRouter key>
pnpm bench:answers --dataset longmemeval --protocol official --answer-model nvidia/nemotron-3-ultra-550b-a55b:free --limit 20 --concurrency 2 --max-total-tokens 1000000
```

The prompts alone are about 15.7, 15.7, 17.8 and 7.1 million tokens for the four full runs, at four characters per token.

| Dataset | SHA-256 of the file used |
|---|---|
| [LongMemEval S, cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| [LoCoMo](https://github.com/snap-research/locomo) | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` |
