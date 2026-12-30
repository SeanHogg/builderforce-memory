# How BuilderForce Memory compares

Use this page to decide whether BuilderForce Memory fits your project, or whether another open-source memory fits better. Researched and measured in December 2026. The method and the tuning detail are in [memory benchmarks](memory-benchmarks.md).

**In short:** pick this one for a small, local memory inside a JavaScript app or an MCP host, with no server, database or API key. On the same retrieval test it has the highest score of six products, 58.13% against 56.11% for agentmemory and 53.69% for Mem0. The lead over agentmemory is within the margin of error, and the test favours conversations saved with the speaker's name. Pick Mem0, Graphiti or Hindsight if you want a model to extract facts and connections for you by default.

## Which one to pick

| If you need | Look at |
|---|---|
| Memory inside a Node or browser app, or an MCP host, with nothing else to run | **BuilderForce Memory** |
| Shared memory across coding agents, with automatic capture and a viewer | agentmemory |
| Automatic fact extraction, with a library, a server or a hosted service | Mem0 |
| Facts that change over time, as a graph you can query at any date | Graphiti |
| A self-hosted memory server with a dashboard and written answers | Hindsight |
| A knowledge graph built from documents and code | Cognee |
| A complete agent, not only its memory | Letta |

## Retrieval, all on the same test

LoCoMo is a public set of long conversations. A question counts only if **every** turn needed to answer it is in the first five results. All rows use the same 1,531 questions and 5,882 turns, and no language model.

| Memory | Questions fully covered | Search used |
|---|---:|---|
| **BuilderForce Memory, default** | **58.13%** | keywords, neighbouring turns and speaker |
| agentmemory 0.9.37 | 56.11% | its evidence index |
| Mem0 2.2.1 | 53.69% | embeddings and keywords |
| BuilderForce Memory, previous default | 46.64% | keywords only |
| BuilderForce Memory, previous default with `all-minilm` | 44.94% | embeddings and keywords |
| Supermemory Local 0.0.9 | 44.42% | its own chunk search |
| LangGraph `InMemoryStore` | 43.83% | embeddings |
| SQLite FTS5, a plain baseline | 42.78% | keywords only |
| Hindsight 1.3.2 | 22.86% | its own chunk search |

How far to trust this table:

- **We ran only our own rows.** The others are [published by agentmemory](https://github.com/rohitg00/agentmemory/blob/HEAD/docs/benchmarks/2026-12-15-retrieval.md), which is itself a competitor and developed against these questions. Our run checks that its input is identical to theirs.
- **The other products ran in reduced local setups.** Mem0 and Hindsight had fact extraction off, and Hindsight and Supermemory had reranking off. Their full products may do better.
- **Small gaps mean little.** Our default is 58.13% give or take 2.5 points. That is clearly ahead of Mem0's 53.69%, but agentmemory's 56.11% is inside the range.
- **We tuned on this dataset too.** The settings were chosen on half the conversations. On the other half, which played no part in the choice, the score rose from 46.18% to 57.16%.
- **The gain depends on speaker names.** Every LoCoMo turn is saved as `Name: text`. Facts saved without a name get only the word-form matching, which is a much smaller gain.
- **The rule leaves out trick questions**, which name the wrong person. We now find much less for those: see [the cost](memory-benchmarks.md#what-the-speaker-boost-costs).

On LongMemEval, where whole sessions are searched, the same rule gives us 85.96% of 470 questions, agentmemory 0.9.37 87.02% and SQLite FTS5 85.11%. Read those as level.

## Answer accuracy, as each vendor publishes it

This is the figure in most vendor headlines: a model answers from the memory, and another model grades it. **These rows are not a ranking**, because each uses its own models, prompts and grading.

| Memory | LongMemEval | LoCoMo | Answering model |
|---|---:|---:|---|
| Mem0, hosted platform | 94.4% | 92.5% | `gpt-5` |
| Zep, current website | 90.2% | 94.7% | `gpt-5.4` |
| Hindsight | 89.0% | not checked | GPT-OSS-120B |
| Zep, 2025 paper | 71.2% | not checked | `gpt-4o` |
| **BuilderForce Memory** | **not measured** | **not measured** | needs an API key with credit |

We have only a trial: 19 of 20 LongMemEval questions on a free model. That is too few to set beside the others. The [benchmarks page](memory-benchmarks.md#answer-accuracy) has the sources, the setups and the commands that would fill our row.

## What it takes to run

| Memory | Licence | You write in | Needs | Model key for basic use |
|---|---|---|---|---|
| **BuilderForce Memory** | MIT | TypeScript, or any MCP host | Node 18, or a browser | No |
| [agentmemory](https://github.com/rohitg00/agentmemory) | Apache-2.0 | Any MCP host, HTTP | Node 20 and its local server | No |
| [Mem0](https://github.com/mem0ai/mem0) | Apache-2.0 | Python, TypeScript | A language model and an embedder | Yes, OpenAI by default |
| [Graphiti](https://github.com/getzep/graphiti) | Apache-2.0 | Python | A graph database, which can be embedded, and a language model | Yes |
| [Hindsight](https://github.com/vectorize-io/hindsight) | MIT | Python, TypeScript, HTTP | Its server or embedded Python package, with PostgreSQL | Yes, or a local model |
| [Cognee](https://github.com/topoteretes/cognee) | Apache-2.0 | Python, TypeScript | Python 3.10 or newer | No, with local models |
| [Letta](https://github.com/letta-ai/letta-code) | Apache-2.0 | TypeScript, terminal | Its agent harness; its cloud is the default | Yes, for local agents |

## Features

"Yes" for another product means its own documentation describes it. A dash means we did not find it there, not that it is missing.

| Feature | BuilderForce | agentmemory | Mem0 | Graphiti | Hindsight | Cognee |
|---|---|---|---|---|---|---|
| Keyword and meaning search combined | Yes; meaning needs an embedder | Yes; meaning needs an embedder | Yes | Yes | Yes | Yes |
| Understands "last week" or "in March 2024" | Yes, English only | – | Yes | – | Yes | – |
| Keeps what a fact used to say | Yes, the last five versions | – | Yes, it only adds | Yes, with validity dates | – | – |
| Extracts facts with a model | Opt-in | Yes, with a model set | Yes | Yes | Yes | Yes |
| Links facts through names | Opt-in; it lowered our scores | Yes, a graph | Yes | Yes, a graph | Yes | Yes, a graph |
| Writes an answer from memory | Opt-in, with your model | – | – | – | Yes | Yes |
| Recall within a token budget | Yes | Yes | – | – | Yes | – |
| MCP server | Yes | Yes | – | Yes | Yes | Yes |
| Dashboard or viewer | No | Yes | Yes, on its server | Only in Zep, its paid sibling | Yes | Yes |

## Where BuilderForce Memory falls short

- When a question names the wrong person, it often misses the right fact, because it favours what the named person said. [The cost, and how to turn it off](memory-benchmarks.md#what-the-speaker-boost-costs).
- Embeddings did not help on LoCoMo when we last measured them, before the current default.
- It does not extract facts unless you connect a model.
- An outdated fact saved under a different key ranks level with the new one. [Why, and how to change it](memory-benchmarks.md#why-the-recency-decay-is-off).
- It has no dashboard and no hosted service.
