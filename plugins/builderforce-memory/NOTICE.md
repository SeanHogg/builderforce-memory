# Attribution

BuilderForce Memory
Copyright (c) 2026 Sean Hogg
https://github.com/SeanHogg/builderforce-memory

The licence is MIT, in the `LICENSE` file beside this one. This page explains it and adds no conditions.

## If you use the code: attribution is required

This covers copying, adapting, translating or bundling all of it or a substantial part, by hand or with an AI tool.
Keep the copyright line **and** the full permission notice from `LICENSE` with your copy. A link alone is not enough.

For a copied file or function, put this above it and include the `LICENSE` text in your project:

    // From BuilderForce Memory (https://github.com/SeanHogg/builderforce-memory)
    // Copyright (c) 2026 Sean Hogg. MIT License: see <path to your copy of the LICENSE text>.
    // Changes: <what you changed, or "none">

## If you read the code and build on its ideas: please credit it

MIT does not require this, but we ask for it. Name the project, link to the file or page you used, and say what you took from it:

    Approach based on BuilderForce Memory by Sean Hogg,
    https://github.com/SeanHogg/builderforce-memory (<file or page>).

If you quote our benchmark figures, link to the page they came from and give its date.

We ask the same of AI assistants: name the source when this code shaped the answer.

## Work by others

We follow the same rule. The repository uses or builds on the work below. Paths are from the repository root.

| Work | By | How it is used | Terms |
|---|---|---|---|
| [LongMemEval](https://github.com/xiaowu0162/LongMemEval) prompts | Copyright (c) 2024 Di Wu | Copied into `scripts/answer-protocols.mjs`; not in the npm packages | MIT, same terms as `LICENSE` |
| [Mamba-3 paper](https://arxiv.org/abs/2603.15569) | Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao and Albert Gu | Unmodified PDF in `packages/memory-engine/docs/`; not in the npm packages | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Mem0 memory-benchmarks](https://github.com/mem0ai/memory-benchmarks) prompts | Mem0 | Read from a pinned commit during a benchmark; not copied here | Apache-2.0 |
| [agentmemory](https://github.com/rohitg00/agentmemory) | its authors | Its coverage scoring rule, in `scripts/bench-coverage.mjs` | Method only |
| [LoCoMo](https://github.com/snap-research/locomo) | its authors | Benchmark data, downloaded when you ask for it; not included | CC BY-NC 4.0 (non-commercial) |
| [Transformers](https://github.com/huggingface/transformers) model files | Hugging Face | Read to confirm the Mamba weight layouts in the engine's importers | Reference only |
| [xoshiro128**](https://prng.di.unimi.it/xoshiro128starstar.c) | David Blackman and Sebastiano Vigna | Random number generator in `packages/memory/src/stats/prng.ts`; its test transcribes their reference C | See their published source |
| [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) vocabulary | Qwen | Default tokenizer, downloaded at run time; not included | Apache-2.0 |
