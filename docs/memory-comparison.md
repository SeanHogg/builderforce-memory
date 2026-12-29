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
| Public benchmark runs | Mem0, Hindsight, Cognee | `pnpm bench:recall` (retrieval only, see below) |
| Hybrid search, diversity rerank, rerank hook, MCP server | Most | Yes |
| Memory blocks that are always in the prompt | Letta | Partly: [`WorkingMemory`](../packages/memory/README.md#short-term-workingmemorybrief-and-the-volatile-tail) |
| Graph database, dashboard, hosted service, neural reranker | Zep, Mem0, Hindsight | No. Basic use needs no server, database or API key |

Sources: [Mem0](https://github.com/mem0ai/mem0), [Graphiti](https://github.com/getzep/graphiti), [Hindsight](https://hindsight.ai/oss/developer/retrieval), [Letta](https://docs.letta.com/v1-sdk/memory/memory-blocks), [Cognee](https://github.com/topoteretes/cognee).

## Measured results

**These are retrieval scores: did the right session or turn come back in the top five? Do not set them beside the figures other projects publish, such as Mem0's 94.4, which grade the answers of an LLM.** No other project was run here.

Every row ranks by keyword (BM25) and importance, with no embedding model. LoCoMo is all 1,981 questions with labeled evidence, over single turns. LongMemEval is 94 questions sampled evenly from the S set, over whole sessions.

| Ranking | LoCoMo recall@5 | LoCoMo nDCG@5 | LongMemEval recall@5 | LongMemEval nDCG@5 |
|---|---:|---:|---:|---:|
| Before (`current`) | 0.106 | 0.077 | 0.842 | 0.811 |
| + `entityWeight: 0.2` | 0.110 | 0.080 | 0.769 | 0.717 |
| + `timeAware` | 0.162 | 0.124 | 0.842 | 0.812 |
| + `contentTerms` | 0.203 | 0.150 | 0.867 | 0.840 |
| **+ `timeAware` + `contentTerms` (MCP default now)** | **0.253** | **0.191** | **0.867** | **0.840** |
| All three | 0.225 | 0.159 | 0.811 | 0.764 |
| *Before, without recency decay* | *0.454* | *0.363* | *0.919* | *0.897* |
| *+ `timeAware`, without recency decay* | *0.476* | *0.384* | *0.929* | *0.908* |

### The recency decay costs more than the new signals gain

The MCP server halves a fact's score every 90 days. These conversations span months and ask about any point in them, so the decay hides most of the older answers. Without it the earlier ranking alone scores 0.454 on LoCoMo, above every ranking that has it. Much of `timeAware`'s gain is the same effect, because a recognised period switches the decay off for that query.

The decay is still on. It is meant for a store whose old facts go stale. These scores do not test that: LongMemEval's 14 sampled `knowledge-update` questions come closest, but they count the outdated session as a right answer too (recall@5 is 0.607 with the decay and 0.964 without). Changing the decay was not part of this work. If your old facts stay true, pass `ranking: { recencyHalfLifeDays: 0 }`.

### How the defaults were chosen

The rule was fixed before the runs, and no weight was tuned on the datasets. Against the earlier ranking, a signal must lose no more than 0.005 recall@5 or nDCG@5 on either dataset, gain at least 0.01 on one, and keep p95 latency within 1.5 times. `timeAware` and `contentTerms` passed, alone and together. `entityWeight` failed on quality.

### Latency

Median of three calls per question, 60 questions, with the rankings interleaved on one store. The machine was busy, so compare the columns, not the absolute times.

| Ranking | LoCoMo p95 | LongMemEval p95 |
|---|---:|---:|
| Before | 9.8 ms | 24.4 ms |
| MCP default now | 6.7 ms | 5.8 ms |

`contentTerms` keeps the terms of the current facts in memory, which is why it is faster. The first query after a start has to compute them: before they were kept, every query took about twice as long as with the earlier ranking.

## Reproduce

```sh
pnpm build
pnpm bench:recall --dataset locomo --download --limit 0 --check
pnpm bench:recall --dataset longmemeval --download --check
```

`--check` compares the scores with `scripts/baselines/`. The datasets are cached in `.bench-data/`, which git ignores; the LongMemEval file is 277 MB. Set `BUILDERFORCE_MEMORY_MODEL` to add rows with embeddings. That has not been measured.

| Dataset | SHA-256 of the file used |
|---|---|
| [LongMemEval S, cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| [LoCoMo](https://github.com/snap-research/locomo) | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` |
