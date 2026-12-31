# Changelog — @seanhogg/builderforce-memory

## 2026.10.118

- Use `MambaSession.cpu.complete` or `completeStream` for offline Mamba-1 inference without WebGPU. Supply a trained checkpoint from memory-engine 2026.10.70, the matching tokenizer and the authenticated tenant, project and stream. No checkpoint ships with the package.
- Pass `cpuReplay` to an existing session or runtime to keep one call local. A mismatched binding fails closed. Omitting the option preserves existing routing.
- More opt-in ranking options: `stemTerms` (join English word forms), `contextWeight` (find a reply through the message beside it), `speakerBoost` (favour what the person named in the query said) and `fusion: 'relative'` (scale both arms per query).
- Ranked recall with embeddings no longer builds a vector index for every query: 4 ms instead of 381 ms on 663 facts. `annThreshold` on `MemoryStore` now applies to `recallSimilar` only.

## 2026.10.117

- Keep what an overwrite replaces: `MemoryStore({ historyLimit })`, `recallHistory(key)`, and `recallRanked(…, { asOf })` for the facts as they were at a past time. Off by default. `forget` deletes the history too.
- New opt-in ranking options: `contentTerms` (ignore function words), `timeAware` (favour the period the query asks about), `entityWeight` (link facts by shared names) and `maxTokens` (recall by token budget).
- `extractFacts` and `rememberConversation` take durable facts out of a conversation; `reflect` answers a question from memory only. All three use the LLM bridge you pass.
- `fromLongMemEval` and `fromLoCoMo` in `./eval` turn the public datasets into recall fixtures, and a benchmark system may have an untimed `prepare` step. Run them with `pnpm bench:recall`.
- `fromLongMemEval` and `fromLoCoMo` take `{ allQuestions: true }`, which keeps the questions with no labeled document, for grading answers. `pnpm bench:answers` does that with the published setups of LongMemEval and Mem0.

## 2026.10.116

- Reduce memory use during similarity searches by streaming candidates and tracking duplicate pairs with compact bucket ranks.
- Bound cache eviction work, remove cancelled model requests directly from the queue, and improve file lock handoff on Windows.

## 2026.10.115

- Batch fact storage operations and reduce repeated scans during retrieval and knowledge indexing.
- Import `MemoryStore` from `@seanhogg/builderforce-memory/memory` to load only the store and its dependencies. The local MCP backend now uses this entry point.

## 2026.10.114

- Bonsai remains the default. Native hosts accept `r4`, browser hosts accept `r4-web`, and both retain `r1` and `r2` compatibility. Re-embed text into a separate index for each new revision. Keep existing indexes readable while rebuilding and preserve their original fingerprints.
- `embedderChainFor(surface)` selects the appropriate history. For an explicit link use `embedderForHost(link, 'native' | 'web')` before checking `acceptedRevisions`. Qwen3-Embedding keeps its separate `r3` and `r3-web` recipes.
- `./knowledge` and `./retrieval` export `engineEmbeddingRevision` for support records and `checkRecipe` for answers. Pass the reported revision to `declaredEmbedderFingerprint` after validation.

## 2026.10.113

- The new `knowledgeIndexHeader` export in `./knowledge` and `./retrieval` checks the stored embedding model and width without loading the cards.
- Exact key matches stay first even when the embedding model gives its vector results extra weight.
- Search keeps matching cards visible during compaction and drops cards removed while a search paused.

### Added — `QWEN3_EMBEDDING`: Qwen3-Embedding 0.6B declared as an embedder, not yet the default (Builderforce OWN-G052)

- New export `QWEN3_EMBEDDING` in `./knowledge` and `./retrieval`: the official Q8_0 file on the native `bfi` engine, 1,024 wide, last-token, normalised, revision `r3` only. `EMBEDDER_CHAIN` is unchanged and Bonsai stays the default.
- Optional `EmbedderDeclaration.engineKey`: the engine's own name for the model in `support().embeddingModels`. A host reads only that entry for such a link. Bonsai has none.
- Optional `ranking` (`DenseRanking`: `rrfK`, `vectorWeight`) on `EmbedderDeclaration` and `EmbedderPort`: the values a search fuses that model's vectors with. Without it the index's `rrfK` (60) and weight 1 hold, as before, so Bonsai's results are the same. It is used only when the vectors take part in the search. No storage format or digest change.
- Making it the default is one edit: `QWEN3_EMBEDDING` first in `EMBEDDER_CHAIN`, Bonsai right after it. Hosts read the earlier default there to start from its index files.
- Tests: `tests/qwen-embedding.test.ts`.

### Changed — the knowledge index does not hold its host's thread, and searches up to 200,000 cards exactly (Builderforce OWN-G042)

- `compact(budget?)` and `search(q, { budget })` take a `CooperativeBudget` and pause by it inside their long loops: converting and coding the vectors, building and pruning the graph, building the lexical terms on a first search, scanning the codes. The bytes, the digest and the hits are the same as without a budget. A search that pauses drops a card removed meanwhile.
- New `loadKnowledgeIndexCooperative(bytes, embedder, budget)` in `./knowledge` and `./retrieval`, and `digestCooperative(budget)` and `serializeCooperative(budget)` on the shipped index: the same outcome as their synchronous forms, in pauses. The two reads reject when the index changes between two pauses.
- New `similarPairsCooperative(opts, budget)` on the shipped index: the pairs of `similarPairs`, in pauses. It rejects like the reads above. Both keep only the best `maxPairs` while they compare, instead of sorting every pair found in one block.
- New `takeTermsFrom(other)` on the shipped index: an index about to replace `other` takes the lexical terms it has built, so its first search does not build them again and two sets are never held. Compaction builds no lexical terms.
- `DEFAULT_INDEX_PARAMS.exactBelow` is 200,000 (was 20,000). At 2,560 dims a graph cost about 34 ms per card to build in one block, and an exact int8 scan about 12 µs per card, so a graph pays for itself only after thousands of searches between two compactions. The graph was measured up to 5,000 cards and the scan up to 80,000; figures above those are projections.
- What `exactBelow` does: with fewer cards than that, `compact()` builds no graph and a dense search compares the query with every card; from that many on it builds the graph. **A search without a `budget` runs that comparison in one block: about 0.24 s at 20,000 cards of 2,560 dims and about 2.4 s at 200,000 (projected).** Pass `search(q, { budget })` on a thread that must stay free. To keep a graph from 20,000 cards on, pass `params: { exactBelow: 20_000 }` (or another value) when the index is created.
- An index stored with `exactBelow` 20,000 (the earlier default) by a version before this one takes 200,000 at its next `compact()`, also when its caller had asked for 20,000: those files do not tell the two apart. An index created with 20,000 by this version keeps it, unless an earlier version writes the file in between. Any other value is the caller's own and stays.
- A write, a compaction or `takeTermsFrom` that lands while a search, a compaction or a cooperative read waits is safe: the waiting call goes on with the snapshot, terms and vectors it began with, a card removed meanwhile is no hit, and a read of the whole state rejects.
- `EmbedderPort.embed` hands its vectors over: the index keeps a unit vector without a copy, so an embedder must not write to a returned array again.
- Compaction holds one copy of the vectors instead of the raw and the unit ones, and drops each as it is coded.
- The int8 dot product is unrolled; its results are the same integers.
- `similarPairs` over 20,000 cards or more uses more blocks (and a budget of 8 candidates per card), so the pairs come from the whole index instead of its first blocks. Below 20,000 nothing changes.
- The file format stays at version 2: `exactBelow` was already in it. Only an index created with exactly 20,000 has one more byte at its end, which older packages do not read. An older package reads a new file and follows the value stored in it. The digest covers the params, so an index has another digest once it takes the new value.
- Tests: `tests/knowledge-index.cooperative.test.ts`, `tests/knowledge-index.interleaved.test.ts`, `tests/knowledge-index.exact.test.ts`.

### Added — `EmbedderDeclaration.acceptedRevisions`: the embedding revisions a link's engine may report

- Optional `acceptedRevisions?: readonly string[]`, oldest first. Absent means only `revision`. Bonsai's link declares `['r1', 'r2']`.
- `r2` is the `r1` recipe with the model's own YaRN position scaling applied. The two give different vectors for one text, so their fingerprints differ and a store never mixes them.
- `BONSAI.revision` stays `r1`: installed readers compare an engine's answer with it and refuse any other. A host that reads the new field accepts both, and labels vectors with the revision its engine reported.
- `declaredEmbedderFingerprint(link, dimension?, revision?)` takes that revision as a new optional third argument and throws when the link does not accept it. Without it the label is the declared `link.revision`, as before, so existing calls are unchanged. A package from before this release ignores a third argument: a consumer that must also run on one passes `{ ...link, revision }` instead.
- The order is a rule for hosts: vectors of a later revision are not rebuilt for an engine that reports an earlier one.
- Additive only: no name is added or removed in `exports.snapshot.json` and there is no storage format change. Pinned in `src/contract/types.contract.test.ts` (`EmbedderDeclaration_acceptedRevisions`). Tests: `tests/embedding-fingerprint.test.ts`.

## 2026.10.112

### Added — `./retrieval`: the persisted web-search analyzer on the shared content-token pipeline (MEM-G121)

- The Builderforce API kept a second prose tokenizer for the web-search index (`api/src/domain/webSearch/textIndex.ts` `tokenize`). It now runs on the same pipeline as `contentTokens`. The pipeline is new and internal (`src/retrieval/contentTokenPipeline.ts`): normalise, split into word runs, segment, admit by length, drop stopwords, stem, cap the length. Each analyzer is one policy value over it. There is no second loop.
- New runtime names in `./retrieval`:
  - `webIndexTokens(text: string): string[]`: the web index terms. Identical to API analyzer version 2.
  - `WEB_INDEX_TOKENIZER_VERSION` (`2`): bumped on any change to the web policy. It starts at 2 to continue the API's `WEB_SEARCH_ANALYZER_VERSION`, so adopting it keeps the stored fingerprint.
  - `WEB_INDEX_MAX_TERM_LENGTH` (`128`): the longest term, in UTF-16 code units (`web_search_terms.term varchar(128)`).
- The policy differences are kept on purpose because each one changes stored terms. They are documented in `webIndexTerms.ts`: lowercase before NFKC; combining marks split a run; one CJK run instead of bigrams; no lone digits; the stopword test on the raw word only; the -ing/-ied/-ies/-ed/-es/-s stemmer; and the UTF-16 length cap applied after stemming.
- Analyzer identity is `WEB_INDEX_TOKENIZER_VERSION` plus a digest of `RECALL_STOPWORDS` (a host fingerprints the set itself, as the API does).
- `contentTokens` output is unchanged. It now delegates to the shared pipeline. The pipeline, its policy type and the web stemmer are not exported.
- Additive only: no name is removed and there is no storage format change. Pinned in `src/contract/types.contract.test.ts` and `exports.snapshot.json`. Tests: `tests/retrieval-contentTokenPipeline.parity.test.ts` compares both profiles with frozen copies of the pre-change implementations over a fixed corpus and 5,000 seeded mixed-script texts.

## 2026.10.111

### Added — `KnowledgeIndex.journal` / `restore`: undo only the touched cards (MEM-09)

- `journal(ids)` records what the index holds of each id now: the card itself (text, hash, keys, vector) or that there is none. It keeps one reference per id and never copies the index. `restore(journal)` puts every journaled id back as it was: a card it held is restored exactly, and a card it did not hold is removed. That undoes every `upsert` and `remove` of those ids made since, so the digest, the searches and the `serialize()` bytes match that moment again. That includes an `upsert` whose embedder threw part-way through. The compacted snapshot is not touched by `upsert` or `remove`, so it needs no undo.
- Precondition: no `compact()` between `journal` and `restore`. A compaction rebuilds the coded snapshot and clears pending vectors, so the journaled cards could no longer be put back exactly. The journal records the compaction it was taken under (the snapshot, fingerprint, dims and scale), and `restore` across a later `compact()` throws and changes nothing.
- A journal from another index throws in `restore`. `KnowledgeIndexJournal` is opaque apart from the `ids` it covers.
- Why: Builderforce's host index rolled a failed all-or-nothing commit back by serializing the whole index (dense vectors included, ~77 MB at 50k × 384) on every commit that changed anything. It now journals only the ids the commit touches.
- Optional on the `KnowledgeIndex` contract, like `ids` and `entry`. Required on `DeterministicKnowledgeIndexType`. New type `KnowledgeIndexJournal`.
- Additive only: no runtime export is added by this item and there is no storage format change. Pinned in `src/contract/types.contract.test.ts` (`KnowledgeIndex_journal`, `KnowledgeIndex_restore`, `KnowledgeIndexJournal_shape`, `DeterministicKnowledgeIndex_journal`). Tests: `tests/knowledge-index.journal.test.ts`.

### Added — `./retrieval`: the shared recall relevance floor (MEM-G001, for MEM-G125)

- The floor that decides whether a recalled candidate is relevant at all, moved from the Builderforce API (`api/src/application/memory/recallRelevance.ts`) so every host applies the same one. Offline VS Code recall had no floor because it lived only in the API.
- New runtime names in `./retrieval`:
  - `RECALL_RELEVANCE_FLOORS` (`{ vector: 0.3, coverage: 0.5, maxRequiredTerms: 3 }`) and `RECALL_MAX_QUERY_TERMS` (12).
  - `recallQueryTerms(query)`: the distinct `contentTokens` of a query, capped at 12.
  - `termMatches(query, text)`: how many of those terms the text mentions. The text is NFKC-normalised and lowercased. A term of three or more characters counts as a substring (like an `ILIKE '%term%'` arm), a shorter one ("id", "3", a CJK bigram) only as a whole term of the text's own `contentTokens`.
  - `requiredTermMatches(total, floors?)`: `min(ceil(coverage × total), maxRequiredTerms)`; unreachable (`Infinity`) for 0 terms.
  - `clearsRelevanceFloor(candidate, floors?)`: `vectorScore >= vector` or `matched >= requiredTermMatches(total)`.
  - `isListingQuery(query)`: whether the query has no content terms (blank, or only stopwords and one-character noise). Such a query is a listing, not a question.
  - `relevancePredicate(query, accessors, floors?)`: the floor alone over the caller's own row type, read through `{ text: (row) => string; vector?: (row) => number | undefined }` (no vector score counts as 0). It does not apply the listing rule: for a listing query only a row at the vector floor passes.
  - `filterRelevant(query, rows, accessors, floors?)`: the rows a recall keeps, in order. A listing query keeps every row (`isListingQuery`); any other query keeps the rows `relevancePredicate` passes.
- New types: `RelevanceFloors`, `RelevanceAccessors<T>`.
- Identical to the API, so the API can delegate with no behaviour change: `RECALL_RELEVANCE_FLOORS`, `termMatches`, `requiredTermMatches` and `clearsRelevanceFloor` are the API's functions of the same names. `recallQueryTerms` is the API's `queryTerms`. `relevancePredicate` is `judgeRecallRelevance(...).clears`, which judges a row on its own text (the API judges every row of one id on the first one's text; the two agree when the text is a function of the id). `isListingQuery` is the content-terms check in `memoryRecallRelevance`. `filterRelevant` has no single API counterpart: it is that check plus the floor. BM25 relevance scoring (`lexicalRelevance` and the judge's `lexical`) stays in the API: this module only decides which candidates clear the floor.
- Additive only: no name is removed and there is no storage format change. Pinned in `src/contract/types.contract.test.ts` and `exports.snapshot.json`. Tests: `tests/retrieval-recallRelevance.test.ts`.

### Changed — `RECALL_STOPWORDS` covers Spanish, French and German (MEM-G122)

- The set was English-only, while the product ships five locales. It now also holds Spanish, French and German closed-class words (articles, prepositions, pronouns, conjunctions, auxiliaries, common adverbs), with accented words in the NFKC, lowercase form `contentTokens` compares against ("más", "über", "daß") and the unaccented spelling a user types where it is not an English word ("mas", "apres"). Chinese needs no list: it is tokenized as character bigrams. It stays one merged set, so a mixed-language question needs no locale.
- The policy for a word that English also uses:
  - It is LEFT OUT, and stays a content term, when it is an English content word, a locale code the product ships, a well-known technical acronym or command, or a time zone. So is a word whose "-s" plural is an English word, because a stopword drops its plural through `foldPlural`.
    - Locale codes: `es`, `en`, `de`, `ja`.
    - Technical terms and time zones: `ses`, `des`, `das`, `ist`, `est`, `cet`, `han`, `del`, `du`, `su`, `er`, `ou`, `os`, `ha`, `ai`, `mit`, `dir`.
    - English words: `con`, `sin`, `son`, `hay`, `era`, `todo`, `sale`, `al`, `uno`, `mi`, `par`, `pour`, `car`, `ton`, `sans`, `plus`, `comment`, `meme`, `pain`, `chat`, `place`, `sa`, `mon`, `aux`, `au`, `pendant`, `ma`, `ta`, `die`, `dies`, `also`, `man`, `war`, `hat`, `bin`, `am`, `fast`, `fur`, `uber`, `im`, `ins`.
  - It is KEPT, and dropped as a stopword despite a rare collision, when it is a core function word of its language: `la`, `le`, `un`, `um`, `et`, `il`, `ce`, `si`, `ni`, `se`, `den`, `para`, `tout`, `los`, `mes`, `esa`, `aus`, `als`.
  - Both lists, with each collision, are in `src/retrieval/recallTerms.ts`.
- English queries tokenize exactly as before. Spanish, French and German questions no longer key recall (and the relevance floor's term count) on their function words. Evermind `recallTokens` reads the same set, so it drops these words too.
- Additive only: no name is added or removed and there is no storage format change. Tests: `tests/retrieval-recallTerms.locales.test.ts`.

## 2026.10.110

### Added — `KnowledgeIndex.entry` and `canonicalIndexKeys` (MEM-09)

- `KnowledgeIndex.entry(id)` returns `{ hash, keys }` for a card the index holds: its stored text hash and its canonical keys. It never returns the card's text, and returns `undefined` for an id the index does not hold. It is a pure read (no state change, the digest is unchanged), returns a copy of the keys, and works the same on an index loaded with `loadKnowledgeIndex`. A host uses it to tell whether a card it is about to write would change the index, including after a load from disk (Builderforce's host index checks it before deciding whether to snapshot for its all-or-nothing commit).
- Optional on the `KnowledgeIndex` contract, like `ids`, so a host's own index is still a `KnowledgeIndex`. Required on `DeterministicKnowledgeIndexType`, the type `createKnowledgeIndex` and `loadKnowledgeIndex` return.
- New type `KnowledgeIndexEntry` (`{ hash: string; keys: readonly string[] }`).
- New runtime name `canonicalIndexKeys(keys)` in `./knowledge` and `./retrieval`: the canonical form the index stores a card's keys in (trimmed, lowercased, empty ones dropped, unique, sorted). It is what `entry` returns, so a host can compare its own card's keys against it.
- Additive only: no name is removed and there is no storage format change. Pinned in `src/contract/types.contract.test.ts` (`KnowledgeIndex_entry`, `KnowledgeIndexEntry_shape`, `DeterministicKnowledgeIndex_entry`, `canonicalIndexKeys_signature`) and `exports.snapshot.json`. Tests: `tests/knowledge-index.entry.test.ts`.

## 2026.10.109

### Added — `./retrieval`: the one recall stopword list and prose tokenizer (MEM-G001)

- New runtime names in `./retrieval`:
  - `RECALL_STOPWORDS`: the function words recall never keys on.
  - `contentTokens(text)`: the content terms of prose, in order and with repeats, so it can be BM25's `tokenize`. The text is NFKC-normalised and lowercased, then split into runs of Unicode letters, combining marks and digits. Chinese and Japanese segments (Script_Extensions Han/Hiragana/Katakana, so ー and 々 stay inside a run) become overlapping character bigrams; a lone character is its own term. Every other word, Hangul included, is kept whole and plural-folded. It is dropped when it or its folded form is a stopword, or when it is a single character that is not a digit.
  - `foldPlural(word)`: drops one trailing "s" from words longer than three letters, except words ending in "-ss", "-us" or "-is" ("access", "status", "analysis"). A singular ending in "s" still folds ("news" → "new"), a known collision.
- The Builderforce API's memory recall, its eval scorer and the cloud repo map use these instead of their own copies.
- The list is the former Evermind `RECALL_STOPWORDS` plus `per`, `was`, `were`, `been`, `being`, `has`, `have`, `had`, `did`, `about`, `into`, `our`, `their`, `its`, `there`, `than`, `then`, `who`, `where`, `should`, `would`, `could`, `but`, `these`, `those`, `not` and `no`.

### Changed — Evermind `recallTokens` reads the shared list

- `rankEvermindRecall` and `countReconciledMemories` now also drop the added function words above. Every word that was already a stopword is still dropped, and `recallTokens` keeps its own tokenization (ASCII, underscores kept, no plural folding). Pinned by `tests/retrieval-recallTerms.test.ts`.
- Additive only: no name is removed and there is no storage format change. The three new names are pinned in `src/contract/types.contract.test.ts` and `exports.snapshot.json`.

## 2026.10.108

### Added — `./eval`: the knowledge recall relevance benchmark (MEM-01)

- A versioned, labeled recall fixture (corpus + cases with graded relevance 1..3, the scopes each caller may read, and no-answer cases) runs through one or more retrieval systems. Per system the report gives recall@k, precision@k, MRR, graded nDCG@k, no-answer accuracy, p50/p95 latency and mean context tokens. Each system's `versions` record makes the numbers attributable.
- A hit the caller may not read FAILS the report: a doc outside the case's allowed scopes, or an id not in the corpus at all, anywhere in the returned list (not only the top k). A system that throws fails it too.
- A committed baseline (`toRecallBaseline`: rounded aggregates, no latency) gates later runs with `compareRecallBaseline`. It refuses a different eval (fixture digest, version or k), carries a failing report's failures into its regressions, fails on a quality drop beyond `maxDrop` (default 0.02) or context growth beyond `maxContextGrowth` (default 10%), and lists improvements and changed system versions (`notes`).
- New runtime names in `./eval`: `runRecallBenchmark`, `compareRecallBaseline`, `toRecallBaseline`, `validateRecallFixture`, `recallFixtureDigest`, `recallAtK`, `precisionAtK`, `reciprocalRank`, `gradedNdcgAtK`, `scopeLeaks`, `isScopeAllowed`, `DEFAULT_RECALL_K`, `DEFAULT_RECALL_MAX_DROP`, `DEFAULT_RECALL_MAX_CONTEXT_GROWTH`.
- New types in `./eval`: `RecallScopeRef`, `RecallCorpusDoc`, `RecallBenchmarkCase`, `RecallBenchmarkFixture`, `RecallHit`, `RecallSystemSpec`, `RecallCaseResult`, `RecallSystemMetrics`, `RecallBenchmarkReport`, `RecallBenchmarkOptions`, `RecallBaseline`, `RecallBaselineSystem`, `RecallBaselineTolerance`, `RecallBaselineVerdict`.
- Additive only: no name is removed and there is no storage format change. `RecallSystemSpec`, `RecallBenchmarkReport` and `RecallBaseline` are pinned in `src/contract/types.contract.test.ts`.

## 2026.10.107

### Changed — knowledge store re-put compares entries by identity first (upstreamed from a Builderforce.ai patch)

- No behaviour change for dense `Extracted[]` input, which is the only input any caller produces.
  `LocalSnapshotStore.putExtracted`'s re-put skip and `ExtractRefs.put`'s claim check compare entries element-wise, identity first, with
  `canonicalJson` only for an entry that is a different object, instead of `canonicalJson` over the whole extracted array. Pinned by
  `src/contract/regression.extractRePut.test.ts`.

## 2026.10.106 — BREAKING

### Added — `@seanhogg/builderforce-memory/tool-contract`: the one memory tool contract (MEM-G117)

- A zero-dependency subpath (it never loads the engine) holding the canonical definition of `memory_recall`, `memory_remember` and `memory_forget`: the parameter table (`query`, `limit`, `key`, `content`, `tags`, `importance`, `ttlMs`, `scope`), `memoryJsonSchema()`, the renamed-parameter table (`RENAMED_MEMORY_PARAMS`), `memoryArgsError()`, `memoryFailureText()`, `memoryRememberedText()`, `memoryForgotText()` and `formatMemoryHit()`.
- `@seanhogg/builderforce-memory-mcp` 2026.10.106, the Builderforce agent-tools registry, the VS Code extension's `remember_fact` / `recall_facts` and the `memory-lancedb` plugin all build their schemas and rejections from it. Each surface's exact before → after values are in its own changelog.
- The public surface snapshot gains the `./tool-contract` subpath. No storage format change.

### What the contract rejects (every implementation, same text)

A call that sends an old name FAILS (`isError: true`) with `<tool> failed: <old> was renamed to <new> in memory tool contract v2.` — it is never ignored and never advertised in a schema.

| Tool | Old name | Send instead | Value change |
| --- | --- | --- | --- |
| `memory_recall` | `topK` | `limit` | none (a count) |
| `memory_recall` | `k` | `limit` | none (a count) |
| `memory_remember` | `ttl_days` | `ttlMs` | milliseconds: `ttlMs = ttl_days × 86400000` (e.g. `ttl_days: 7` → `ttlMs: 604800000`) |
| `memory_remember` | `text` (memory-lancedb `memory_store`) | `content` | none |
| `memory_forget` | `memoryId` (memory-lancedb) | `key` | none (the memory's id) |

- `ttlMs` is capped at 365 days (`MEMORY_TTL_MAX_DAYS`): the schema's `maximum` is `31536000000`. A larger value fails schema validation where the host validates (the MCP server); the Builderforce cloud store additionally clamps every TTL to 1–365 days.
- `memoryFailureText(tool, err)` uses an `Error`'s message only: `memory_recall failed: down`, never `memory_recall failed: Error: down`.

## 2026.10.105

2026.10.103 and 2026.10.104 were tagged but never published: the new regression test used a spy global that this package's ESM Jest does not define (`vi`, then `jest`), so both release runs failed before publishing. 2026.10.105 carries the same changes with the test importing `jest` from `@jest/globals`.

### Fixed — an `onError` that throws can no longer break the store

- `LocalSnapshotStore` reports every recovered failure through ONE guarded reporter: an `onError` that throws is caught and logged (`console.error('builderforce-memory: onError threw', …)`), so it never becomes an unhandled rejection from a background checkpoint, a rejected mutation that already succeeded in memory, a failed read or a failed load.
- The `onError` list now names every case: a failed checkpoint or row-cap apply inside `batched`, a failed extract-log compaction at load, and in row mode a failed `changedElsewhere` check or its reload (the read answers from memory; the next read checks again). That last case was already reported in 2026.10.102 but missing from its notes.

## 2026.10.102

### Fixed — two host-thread stalls in a review (measured in VS Code extension-host profiles)

- The review's analyzer-output store loop (`storeAnalysed`) is cooperative: it hands the event loop back whenever the `CooperativeBudget` (default ~12 ms) is due, and stops after a pause once the run's signal is aborted (the run is then marked aborted, so no analysis stamp is saved). A store answering in microtasks no longer turns thousands of `hasExtracted` / `putExtracted` calls into one macrotask.
- A row-persisted `LocalSnapshotStore` (`opts.rows`) inside `batched` now also applies its pending delta once it holds `ROW_APPLY_CAP` (512) marked rows, awaited, instead of only on `checkpointMs`: a review reaches the host as many bounded transactions, not one batch-end transaction carrying every body, fact and relation. The bound counts ROWS, not bytes (an extract-body row is larger than a fact row). Every apply is still ONE `RowPersistence.apply`; a mutation's rows are never split across applies (an apply may exceed the cap by the rows of the one mutation that crossed it), so a scope row with its `lastDigest` still commits with its facts. A failed cap apply backs off `checkpointMs` and is written (and thrown) by the batch end, like a failed checkpoint; any successful apply ends the back-off, so `checkpointMs: Infinity` no longer disables the cap after one failure.
- The row store's body `preload` checks the cooperative budget between its 64-hash chunks.
- Internal: when the store persists (dirty flag, persist chain, checkpoints, row cap) moved to `stores/persistSchedule.ts`; the ports and options to `stores/snapshotPorts.ts` (re-exported unchanged).

### Added

- `ROW_APPLY_CAP` (from `./knowledge`).
- `LocalSnapshotStoreOptions.onError(err)`: told about every failure the store recovers from on its own (a failed checkpoint or row-cap apply inside `batched`, a failed extract-log compaction at load), which were silent before.
- `LocalSnapshotStoreOptions.reloadEveryMs` (row mode, default 0 = unchanged): a read checks `changedElsewhere` and reloads the whole store at most once per this many ms, so another window's frequent commits (one per `ROW_APPLY_CAP` rows) do not cost every window a whole-store reload each. A host sets it, e.g. to `checkpointMs`.
- No storage format change.

## 2026.10.101

### Added — `toCardsCooperative`: cards without an event-loop stall

- `toCardsCooperative(graph, budget?, signal?)` (from `./knowledge`): `toCards` driven cooperatively. It yields to the event loop whenever the `CooperativeBudget` (default ~12 ms) is due and returns `null` when `signal` is aborted. The cards equal `toCards` exactly: one card builder, two drivers. The `CooperativeBudget` type is now exported from `./knowledge`.
- `toCards` output is unchanged. No storage format change.

## 2026.10.100

### Fixed — knowledge index tokenizer CPU (measured in VS Code extension-host profiles)

- `codeTokenize` hoists its Unicode regexes to module constants (they were compiled per word in the bundled output) and skips the camel split for words with no uppercase letter. Output is token-for-token identical.
- The lexical tier is now lazy: `LexicalIndex.set` records the text and tokenizes on the first `search`, so `loadKnowledgeIndex` no longer tokenizes every card up front. Results after the lazy build equal the eager build. No storage format change.

## 2026.10.99

### Added — `./workspace`: the versioned `.builderforce/` layout and long-term memory files

- `WORKSPACE_MANIFEST` (layout v2), `entryKind`, `machineLocalEntries`, `serializeManifest`, `readManifestVersion`, `MANIFEST_FILE`, `MEMORY_SESSION_DIR`, `MEMORY_LONG_TERM_DIR`: the manifest classifies every `.builderforce/` entry as committed or machine-local.
- `MANIFEST_MIGRATIONS`, `planUpgrade`, `upgradeWorkspace` (through an injected `WorkspaceFs`): v1 → v2 moves dated notes and `team-memory.json` into `memory/session/`. Idempotent, never overwrites, never touches a folder written by a newer release, stamps the manifest last.
- `promoteToLongTerm`, `renderLongTermArea`, `parseLongTermArea`, `longTermFileName`, `readLongTermAreas`, `writeLongTermAreas`: one committed markdown file per code area under `memory/long-term/`. `MAX_LONG_TERM_FACTS` (50) is the per-area cap on stored facts; the oldest are dropped past it.
- The public types (`EntryKind`, `WorkspaceManifest`, `UpgradeStep`, `ManifestMigration`, `UpgradePlan`, `WorkspaceFs`, `UpgradeResult`, `LongTermFact`, `LongTermArea`, `PromotionInput`) are pinned in `types.contract.test.ts`.
- No change to existing exports or storage formats.

## 2026.10.96

### Added — hosted embedder providers on the declared chain

- `HOSTED_EMBEDDER_PROVIDERS`, `hostedEmbedderModel`, `hostedEmbedderLink` and the `HostedEmbedderProvider` type: the opt-in hosted embedding APIs (openai, gemini, voyage) as chain data, with their default models, config prefixes and input caps. A hosted link has its own fingerprint, so a store written by one is re-embedded, never mixed, when the provider or model changes. Hosts no longer name these model ids themselves.

## 2026.10.95

### Added — one embedding-fingerprint policy and the declared embedder chain (CIX-G012)

- `formatEmbeddingFingerprint`, `parseEmbeddingFingerprint`, `fingerprintStatus`, `isFingerprintCurrent` and the `EmbeddingFingerprint` / `EmbeddingPooling` / `FingerprintStatus` types (from `./knowledge` and `./retrieval`): the one shape of a fingerprint (`emb1|vendor|model|revision|dimension|pooling|l2|raw`) and the one stale rule. A store whose recorded fingerprint is missing, legacy or different reads as stale and is re-embedded; vectors of two fingerprints are never compared.
- `EMBEDDER_CHAIN`, `embedderChainFor(surface)`, `declaredEmbedderFingerprint(link, dimension?)` and the `EmbedderDeclaration` / `EmbedderSurface` types: the declared chain as data. The default is Bonsai 4B (`bonsai-4b-q1_0`, last-token pooling, L2-normalised) on the `bfi` engine for the editor, the agent runtime and the browser; the Worker API's failover (Workers AI bge-m3, 1024 dimensions) is a second link with its own fingerprint.
- The knowledge index (`denseReady`, `compact`) and the knowledge memory (`load`, `ingest`) decide staleness through `isFingerprintCurrent`.
- No storage format change: the fingerprint stays a string in every stored form. An index or knowledge store written with no fingerprint, or with a legacy one (`Xenova/bge-small-en-v1.5:fp32:cls:…`, `fastembed/bge-small-en-v1.5`), still loads, serves its lexical tier and is re-embedded by `compact()` / re-ingest.

### Added — code chunk records in the knowledge index

- `chunkRecordDocs(file, chunks)`, `chunkRecordDoc(record)`, `chunkRecordId(ref)`, `parseChunkRecordId(id)` and `chunkRecordBody(lines, chunk)` (from `./knowledge` and `./retrieval`): a definition-sized slice of a file's body as an ordinary `IndexDoc`, so the lexical and dense tiers can find code by what it says. No storage format change: a chunk record serializes, digests and re-embeds like any other doc, and an index with no chunk records is byte-identical to before. The ids and text are the shape the code index already wrote, so existing indexes stay valid. The cutting itself stays in `@builderforce/code/chunk`.
- `codeTokenize` is the one code-aware tokenizer: the cases the native `terms.rs` and the repo map's term mirror pinned are now tests here.

## 2026.10.91

- Fixed: `tests/knowledge-index.perf.test.ts` used vitest-only `describe.runIf` under Jest; 2026.10.90 never published because of it.

## 2026.10.90 (not published)

### Changed — retrieval `chunkText`

- **Breaking:** `chunkText` is removed from `@seanhogg/builderforce-memory/working`. Import `chunkText` from the root or `./retrieval` instead; pass `exact: true` for the old lossless round-trip behaviour (nothing trimmed, no overlap).
- New `exact` option on `chunkText` (retrieval): the same recursive split, packed greedily, so the chunk texts concatenate back to the input.

### Fixed

- A hard cut never splits a UTF-16 surrogate pair.
- Every default-mode chunk's `start` is its true offset into the original text (`text.slice(start, start + chunk.text.length) === chunk.text`). Chunks cut by the hard split used to report `start: 0`.
- No chunk repeats the previous one: the overlap carry is always shorter than the chunk it comes from, so every chunk ends strictly after the previous chunk.
- The overlap carry always makes progress. With `chunkOverlap` = `chunkSize - 1` (the clamp of the default 200 for any `chunkSize` up to 201) on astral text, the buffer never shrank and `chunkText` looped forever.

### Added

- `indexedDbSemanticCache(factory, dbName?)`: a `SemanticCachePersistence` that stores semantic-cache vectors in IndexedDB through structured clone, one read/write transaction per append, with `close()`.

## 2026.10.89

### Added — `@seanhogg/builderforce-memory-mcp`

- A bundler host can now pass the modules it imported statically, because the indirect imports esbuild cannot see no longer resolve in a VSIX. New optional inputs:
  - `engine` on `openExperienceHost`, `createEvermindEmbedder` and `createRecallEmbedder`. It is also threaded into `host.loadModel()` and `host.modelVersion()`.
  - `memory`, `idbFactory` and `engine` on `createLocalMemoryStoreBackend`.
- With none supplied, behaviour is unchanged.

## 2026.10.88

### Added — `@seanhogg/builderforce-memory-mcp/experience`

- A new subpath export lets a host run Teach-once skills, routines and the run audit trail in-process. It needs no MCP server and no `BUILDERFORCE_MEMORY_EXPERIENCE` env. It exports:
  - `openExperienceHost`, which rejects when the engine peer is missing. The root `createExperienceHost` still returns null.
  - `saveEpisode`, `compileSkill`, `scheduleSkill`, `skillsDue`, `startRun`, `stepRun` and `finishRun`.
  - `asEpisode`, `FileExperienceStore` and `trainExperience`.
- The MCP experience tools now call the same operations. Their output is unchanged.

## 2026.10.87

### Changed — ONE stat model (`./knowledge`)

- The stat manifest of agent-tools moved here and replaced memory's own ms-precision prefilter. New exports:
  `StatRow`, `StatSet`, `StatDelta`, `HashCache`, `GitHints`, `FileStat`, `EMPTY_STAT_SET`, `msToNs`, `reusedHash`,
  `sameRow`, `StatSetMemo`, `memoryHashCache`, `deferredHashCache`.
- **Breaking, no known caller:** `isRacy` is now `isRacy(mtimeNs, refNs)` (ns, one-sided: future mtimes are racy).
  Removed `statMatches`, `prefilterStats`, `createStatPrefilter`, `StatRecord`, `StatManifestEntry`, `PrefilterDecision`
  (superseded by `reusedHash` and `StatRow`), and the ingest-manifest persistence `loadStatManifest`, `saveStatManifest`,
  `statManifestKey` (no production caller: hosts back the `HashCache` port with `memoryHashCache` or their own store, so
  the old `entries` blob is simply no longer read). Kept: `RACY_WINDOW_MS`.
- **Fixed:** `msToNs` lost precision for a current epoch time (`ms * 1e6` exceeds 2^53, so `1_700_000_000_123` became
  `1700000000123000064n`); it now scales the whole ms in BigInt and adds the fractional ns, so it is exact.

## 2026.10.85

### Changed — a stored graph's build holds memory in proportion to one item, not the repository (`./knowledge`)

- **Streaming digest.** `graphDigest` writes its canonical input straight into the incremental `Sha256`
  (new export `writeCanonicalJson(value, write)`, the same bytes as `canonicalJson`; a generator is written
  as an array). It no longer builds the mapped, key-sorted copy, the one JSON string and its UTF-8 buffer of
  every extract at once. Digests are byte-identical, so no cache key changes.
- **Bodies can be released.** New `LocalSnapshotStore.releaseExtracted()`: in row mode it drops the extract
  bodies held in memory (a later `getExtracted` reads them again) and returns true. It refuses (false) while a
  row waits to be written or an apply is in flight, and is always false in snapshot mode.

## 2026.10.84

### Changed — B7 folds growing restatements and keeps their new sentences (`./working`, chat #168571 W5)

- **One normalizer.** The word-set measures (`wordOverlap`, `wordContained`, `isRepeatedNarration`,
  `NARRATION_OVERLAP`) moved verbatim to `working/narrationOverlap.ts` and are re-exported from
  `fold.ts` and `./working` unchanged. New shared export `leadSentenceOverlap(a, b)`: token Jaccard
  of the two texts' FIRST sentence, normalized case/punctuation/backtick-insensitively. The host-side
  `repeatedNarration` detector imports this same function — no second copy.
- **`foldRepeatedNarration` folds on lead overlap.** A tool-call narration now folds when its
  lead-sentence overlap with the most recent kept narration is ≥ `LEAD_SENTENCE_OVERLAP` (0.7) OR the
  whole-text overlap is ≥ `NARRATION_OVERLAP` (0.8) as before. A growing restatement keeps its lead
  sentence while its whole-text Jaccard falls below 0.8 — the lead rule is what catches it.
- **On fold, new sentences survive.** Only sentences whose own overlap with EVERY earlier kept
  sentence is < 0.7 are kept (`newNarrationSentences`); the restated ones collapse to
  `RESTATEMENT_NOTE` (`"(restates earlier finding)"`). When nothing new remains the whole narration
  still becomes `PROGRESS_NOTE`, so the existing B7 behaviour is unchanged for pure repeats.
- New exports (`./working`): `leadSentenceOverlap`, `LEAD_SENTENCE_OVERLAP`, `RESTATEMENT_NOTE`,
  `splitSentences`, `newNarrationSentences`. Minor, non-breaking: added names only; existing
  assertions run unchanged. Regression: `src/contract/regression.narrationFold.test.ts` (7 growing
  restatements modeled on chat #168571).

### Changed — `merkleTree`, `canonicalListing` and `changedPaths` are async and cooperative (`./knowledge`, PRD 41 §B2 step 4 follow-up)

- The three Merkle helpers (`merkle.ts`) now return Promises and yield to the event loop on a
  {@link CooperativeBudget} every ~12 ms by default (the plan passes its own walk's budget, so
  the yields are one budget across the whole plan). A host that plans on its UI thread (the
  VS Code extension host) no longer blocks the event loop over a tens-of-thousands-of-files
  listing. New export: the `MerkleOptions` type. BREAKING: `await` the results at every call
  site (`planDetail`, the VS Code run-delta side facts).

### Added — stat prefilter and stratified fixed-point rule evaluation (`./knowledge`, PRD 41 §B2 steps 1–2, §B5, §B8)

- **Stat prefilter** (`statManifest.ts`): a per-root manifest of `(path, size, mtimeNs, fileId, hash, recordedAtMs)` so a warm plan reuses a stored content hash without reading the file. Stats are BigInt (Windows file ids and ns mtimes lose precision as JS numbers); git's racy-file rule re-hashes any file whose mtime is within `RACY_WINDOW_MS` of the manifest write or of plan time. New exports: `RACY_WINDOW_MS`, `statManifestKey`, `statMatches`, `isRacy`, `prefilterStats`, `createStatPrefilter`, `loadStatManifest`, `saveStatManifest`, and types `StatRecord`, `StatManifestEntry`, `PrefilterDecision`.
- **Fixed-point rules** (`rules/fixpointRules.ts`): stratified, semi-naive fixed-point evaluation over the one-pass `evaluateRules`. A rule's `extraInputs` entry may name a derived row source (`RowSourceInput`); rules are stratified by their declared row dependencies (a cycle is `fact_rule_unstratifiable:<id>`, recursion rejected not guessed), and each stratum iterates to a fixed point bounded by `MAX_FIXPOINT_ITERATIONS` (`fact_rule_fixpoint_unbounded:<ids>`). New exports: `evaluateRulesFixpoint`, `isRowSourceInput`, `MAX_FIXPOINT_ITERATIONS`, type `FixpointResult`.
- `PlanDetail.planShapeVersion` (now 2) is included in `ReviewReport.digest`, so a manifest/plan shape change moves every scope's digest and a run delta never compares across one (§B8.4).
- Analyzer failures are recorded on `ReviewReport.analyzerStatus` so a failed analyzer's findings compare `not_comparable` instead of reading as a fix (§8, C9).
- Minor, non-breaking: new names only, plus one new required `PlanDetail` field the plan itself sets.

### Changed

- EXTRACTOR_VERSION 6 → 7, so cached code extracts re-run after the code pack began extracting deploy descriptors (Dockerfile, wrangler, compose, k8s, workflows, package.json) as deployable units and adding a per-file `concurrency` badge (PRD 43).

## 2026.10.80

### Changed — `saveFactGraph` fast path: O(changes), not O(files) (`./knowledge`, PRD 41 §B4)

- **Fast path.** With a `previous` `StoredFactGraph`, `saveFactGraph` reads only `readVersion()`. When the store is at `previous`'s epoch and generation it holds exactly `previous.graph`, so the manifest and derived rows are diffed against it in memory, and neither `readManifest()` nor `derivedRows()` is called.
- **Fallback.** Without a `previous`, or with a stale or foreign one, the save diffs against the stored manifest and rows as before.
- **Unchanged.** The commit is still the `writeManifest` version compare-and-swap, so a writer that lands between the version read and the commit makes the save reject `fact_store_generation_conflict`.
- **Fewer derived writes.** A derived row whose identity changed but whose content is equal is no longer rewritten.
- Regression tests (`src/contract/regression.factStoreFastPath.test.ts`):
  - a counting adapter shows zero `readManifest` / `derivedRows` calls on matched saves;
  - incremental fast-path saves equal a from-scratch save;
  - the stale-`previous` and reset (ABA) cases fall back to the store diff and still dump equal to the graph;
  - a racing writer makes the save conflict.
- Minor, non-breaking: same signature, fewer reads.

### Added — `buildGraph` findings provider (`./knowledge`, PRD 41 §B5 host seam)

- **`BuildGraphOptions.findings?: FindingsProvider`** (`{ kinds: readonly string[]; findings({ graph, knowledge }): Finding[] }`).
  - `buildGraph` calls it ONCE with the WHOLE, untruncated graph (its `findings` still empty) and the `KnowledgeFacts` built from it.
  - Its findings replace every built-in and pack finding of the kinds it owns. A generic rule whose id is owned is not run at all, and provider output of other kinds is dropped.
  - Provider findings are normalized like pack findings, and truncation keeps their nodes like any finding's.
- **`computeFindingsWith(g, packs, registries, nearDuplicates, provider)`** is the same composition outside `buildGraph`. `computeFindings` is unchanged; both now share one normalize/dedupe/sort tail.
- **Why a provider, not a returned `fullGraph`.** Findings were already computed over the whole graph before truncation, so the gap was never the input: it was that the host (the VS Code fact index) had no way to serve its own incrementally maintained findings for the kinds it owns. A provider plugs in at the one point that already sees the whole graph:
  - it adds no second graph to every `buildGraph` result (a `fullGraph` would roughly double the payload of a cut view);
  - it runs no built-in rule twice;
  - when absent, the output is byte-identical.
- Regression tests (`src/contract/regression.findingsProvider.test.ts`):
  - without a provider (and with one that owns no kinds) the output is byte-identical, and its findings equal an untruncated build's;
  - a truncated build with a provider gets the provider's findings for its kinds, computed over the whole graph, and keeps their nodes.
- Minor, non-breaking: an optional option and new exports (`computeFindingsWith`; type `FindingsProvider`).

## 2026.10.79

- Depends on `@seanhogg/builderforce-memory-engine` 2026.10.65, which adds the light `./ml/tasks/check-scheduler` subpath (no engine root). No API change in this package.

## 2026.10.78

- Depends on `@seanhogg/builderforce-memory-engine` 2026.10.64, which adds the `run.check-scheduler` ml task row and its model card (PRD 41 §D9.1). No API change in this package.

## 2026.10.77

### Added — FactStorePort: persist and restore the fact graph (`./knowledge`, PRD 41 §B4, §B8.6)

- **`FactStorePort`** (batch, `Awaitable<T>` so the synchronous SQLite adapter and an async Worker adapter fit one port):
  - objects: `getObjects(hashes) → Map`, `putObjects(Map hash → json)` (write-once);
  - version: `readVersion()` → `FactStoreVersion { epoch, generation }`. The `epoch` is a random id minted when the store is created or `reset()`, so a reset store is never mistaken for the old one (no ABA);
  - `readManifest()` → `FactStoreManifest { epoch, generation, files: path → FactManifestEntry }`;
  - `writeManifest(delta: FactManifestDelta, derivedPuts, derivedDeletes)` in ONE transaction. It compares and swaps the version (epoch equal, generation = stored + 1, else `fact_store_generation_conflict`) and refuses a put whose object is not stored (`fact_store_object_missing`);
  - `derivedRows()` (bulk), `sweepObjects(expected)` (ONE transaction: compare and swap, bump the generation, delete unreferenced objects), `reset()`.

  The graph maps 1:1: FileFacts objects as `factsJson` under `factsHash`; the manifest as path → `{ factsHash, contentHash, kinds }`; derived rows under `derivedRowKey` with their `inputs` trace.
- **Adapters (documented on the port).**
  - Node: the G03 SQLite store, with `writeManifest` and `sweepObjects` each in one `BEGIN IMMEDIATE` transaction. Stat and git-blob columns stay adapter-private and never enter the dump (§B8.3).
  - Worker: behind a Durable Object (transactional storage), or manifest + derived as ONE R2 object written with an `onlyIf` etag. Plain KV cannot implement the port.
- **`saveFactGraph(port, graph, previous?: StoredFactGraph)`** writes only the delta.
  - Objects of new or moved manifest entries go first, then the manifest delta and the derived puts/deletes in one `writeManifest`.
  - Derived rows are diffed by identity against `previous.graph` ONLY when `previous` is at the stored epoch and generation. Otherwise they are diffed against the stored rows, so a stale `previous` never trusts identity.
  - Returns `FactStoreSaveResult`, which extends `StoredFactGraph { epoch, generation, graph }` and can be passed as the next `previous`.
- **`loadFactGraph(port, { verify?: 'full' | 'manifest' })`** → `StoredFactGraph` restores a graph `updateFactGraph` continues from with early cutoff intact (restored traces are reused, not rerun).
  - `full` (default): every object must hash to its address. `manifest`: trusts the address and checks the content and kind hashes only.
  - The version is re-read after the rows. A write that landed mid-load retries (up to `FACT_STORE_LOAD_ATTEMPTS` = 3), then the load rejects `fact_store_generation_conflict:load`, so a graph never mixes generations.
  - Bad JSON is `fact_store_object_corrupt`. A derived row under the wrong key is `fact_store_derived_corrupt`.
- **`sweepFactStore(port)`** removes unreferenced objects and bumps the generation only when it removed any (a no-op sweep leaves the version unchanged). A writer whose objects a sweep removed then conflicts on its manifest write and re-puts them on retry.
- **`factStoreDump(port)`** is the port's canonical dump, equal to `factGraphDump` of the loaded graph. **`memoryFactStore()`** is the in-memory reference adapter (`MemoryFactStore`, plus `objectHashes()`).
- **Recovery contract (hosts).**
  - Saves to one store are serialized within a process.
  - On `fact_store_generation_conflict`: `loadFactGraph`, re-apply the pending `FactChange`s, then `saveFactGraph` with the loaded `StoredFactGraph`. Retry a bounded number of times.
  - On `fact_store_object_missing`, `_object_corrupt`, `_manifest_corrupt` or `_derived_corrupt`: the store is a disposable cache. Call `reset()` and rebuild.
- **`factsJson(f)`** and **`factsWireForm(f)`** give the canonical bytes a store keeps under `factsHash`. The wire form omits empty `mounts` and `uses`. The wire form, `factsHash` and `factKindHashes` now live in `facts/factsHash.ts`; their `./knowledge` exports are unchanged.
- Contract tests (`src/knowledge/rules/factStore.test.ts`):
  - round trip;
  - an incremental save after an update equals a from-scratch save;
  - a stale `previous` after another writer changed only derived rows (regression);
  - load → update reuses traces;
  - a write interrupted between the object puts and the manifest leaves the previous manifest valid;
  - a mid-load write retries;
  - sweep vs writer;
  - corruption, and `reset()`.
- Minor, non-breaking: new exports only.

### Added — router mounts and `use` guard semantics (`./knowledge`, PRD 41 §C5.1)

- **New fact fields.** All are `structure` facts, sorted by `order` in `canonicalFileFacts`.
  - **`FileFacts.mounts?: MountFact[]`**: `{ prefix, target, order, router?, guards? }`, for `app.route('/api', sub)` and `app.use('/api', [guards…,] subRouter)`. `target` is an import specifier or a local router binding.
  - **`FileFacts.uses?: UseFact[]`**: `{ path, match?: 'prefix' | 'exact', guards, order, router? }`, for `app.use(path?, guard)`.
  - **`EntryPointFact.order?`** and **`EntryPointFact.router?`**. `order` is a registration index on one counter shared with uses and mounts. It is not a line number and not a byte offset, and it must be a non-negative integer (else `file_facts_invalid_order`). `router` is the local router binding.
- **Older objects.** `readFileFacts` of an older object gives `mounts: []` and `uses: []`.
- **`canonicalFileFacts` output** now always carries `mounts: []` and `uses: []`. It also:
  - drops `match: 'prefix'` (the default);
  - normalizes a mount prefix (`api/` → `/api`, `normalizeMountPrefix`) and a use path (`/admin/` → `/admin`; `''` stays the every-path form);
  - throws `file_facts_invalid_order` for a bad order: producers catch it per file at extraction time and treat it as an extract failure;
  - omits empty mount `guards` and an absent `router`.
- **Hash-stable.** Empty `mounts`/`uses` and absent `router`/`order`/`guards` are omitted from every hash, the stored JSON and the dump. A golden test pins the `factsHash` and kind hashes of a v3 fixture as computed by the 2026.10.72 code (`src/knowledge/facts/factsHash.test.ts`).
- **Semantics, explicit (`effectiveGuards`):**
  - Routes, uses and mounts belong to their router. A use on `adminRouter` never guards `publicRouter`.
  - A `use` guards only routes of its router registered AFTER it whose path its pattern covers.
  - A mounted sub-router inherits:
    - the mounting router's uses registered before the mount that cover the prefix-joined path;
    - the mount's inline `guards`.
  - `entryPoints[].guards` are the registration's own guards (inline middleware, wrappers).
  - A producer that emits `uses` MUST set `order` on every entry point. Without it, every covering use applies and those guards are listed in `guardsInferred`, so a rule can downgrade them to heuristic.
- **`effectiveGuards(fileFacts, resolvedMounts, opts?: { path?, router?, maxDepth? })`** → `EffectiveGuardsResult { entryPoints, truncated, unresolved }`.
  - Each entry point is an `EffectiveEntryPoint` (`file`, `via`, `guardsInferred`), with prefix-joined keys and the mounting files added to `chain`.
  - Local router mounts resolve within the file, and the parent router's routes are not re-emitted.
  - Nested mounts are followed up to `MAX_MOUNT_DEPTH` = 8. Cycles are cut by the (file, router) pairs on the stack. Mounts cut by depth or a cycle are counted in `truncated`, unresolved ones in `unresolved`.
- **Root routers.** It runs on ROOT routers only. `rootRouters(files, resolveMount)` → `RootRouter[]` (`{ path, router }`, `''` = the default router) lists them PER ROUTER: a mounted file's second, unmounted router is still a root, and for routers that only mount each other the lowest (path, router) is chosen deterministically. `resolveMount` returns a `MountTarget { path, router? }`.
- **Helpers.** `routePathCovers` matches `/api/*`, `/api*` (a trailing `*` on the last segment), `:x`, optional `:x?` and Hono `:id{regex}`. `joinRoutePath` joins a prefix and a route path.
- **Consumers that read `entryPoints[].guards` directly must switch to `effectiveGuards`** in the same change in which a producer starts emitting `uses`. Those guards are no longer folded into `entryPoints[].guards`.
- Golden tests (`src/knowledge/facts/guards.test.ts`):
  - a path-scoped `use` registered after a route does not guard it;
  - two routers in one file;
  - a same-file local mount;
  - a mounted sub-router inherits its mounting app's guards;
  - `router.use('/api', requireAuth, apiRouter)`;
  - unknown order (both sides);
  - depth, cycles, unresolved mounts;
  - every path-pattern form.
- Type contract: `FileFacts_keys` and `EntryPointFact_shape` extended with the new optional fields.
- Minor, non-breaking: optional fields and new exports only.

## 2026.10.76

### Fixed — createRng (xoshiro128**) used a rotate where the algorithm shifts (`./stats`, shipped wrong in 2026.10.72)

- **What broke.** `createRng` computed `t = rotl(s1, 9)`; the reference xoshiro128** (Blackman & Vigna) uses a plain shift, `t = s1 << 9`. With the rotate the state degenerates: streams collapse to 0 after about 120 draws (every stream stuck at 0 from draw 118–135; 98.8% of 2,000 seeds × 10,000 draws were exact zeros). Every stochastic routine in `./stats` inherited it: `pairedBootstrapCi` (2,000 × n draws from one stream) returned collapsed CIs, and `thompsonSample` / `thompsonRank` / `normalDraw` draws were biased over long streams. The step now matches the reference line for line; `seedWords` cannot produce the all-zero state (a bijective finaliser over four distinct inputs), so no guard is needed.
- **Every seeded output changes once.** Same seed, same output still holds, but the values are new: seeded layouts, bootstrap bounds, Thompson picks and anything else drawn from `createRng`. Callers that pinned seeded values must re-pin them.
- Regression tests: `src/contract/regression.prng.test.ts`. They cover a match against an inline BigInt transcription of the reference C over 10,000 draws for 50 seeds (plus a hand-derived known answer for the state (1, 2, 3, 4)), no stream collapse across 200 seeds × 2,000 draws (fails on the rotate: every seed collapses), mean and variance of 1M draws, and a bootstrap CI on a noisy no-shift series that contains 0.

## 2026.10.75

### Added — stats: `meanAndSd` (`./stats`, PRD 41 §D13)

- stats: `meanAndSd` (Welford, sample sd, non-finite skipped) — the one mean/sd for predicted measures (PRD 41 §D13). Returns `{ n, mean, sd, nonFinite }` (type `MeanAndSd`); n = 0 gives mean NaN, sd 0; n = 1 gives sd 0.

## 2026.10.74

### Fixed — Wilcoxon signed-rank, paired Hodges–Lehmann and the paired bootstrap (`./stats`, shipped wrong in 2026.10.72)

- **`wilcoxonSignedRank` p-values were wrong for every n.** The exact null CDF was built once for n = 60 and indexed with W+ for any n, so p ≈ 0 for every input with n ≤ 60 (a null 10-pair series gave 2.2e-15; n = 3 gave 8.7e-18). Above 60 the "normal" branch used exp(−z²/2), not a normal tail. Now:
  - **n ≤ 50** (`WILCOXON_EXACT_MAX_N`): an EXACT two-sided p from the permutation distribution of W+ built for this n by DP over the (doubled, so mid-ranks are integers) ranks — conditional on ties.
  - **n > 50**: normal approximation with continuity correction ½ and the tie variance correction Σ(t³ − t)/48, two-sided normal tail. The tail uses the upper incomplete gamma Q directly, so a far tail is a tiny positive number (n = 100 all positive ≈ 4e-18), not 0. At n = 50 the two methods agree within 0.001 for p < 0.1.
  - **Non-finite differences** (NaN, ±Infinity) are dropped from the test, the estimate and `pairedBootstrapCi`. `WilcoxonResult` gains a required **`nonFinite`** count; it is additive for readers.
  - **Zeros:** Wilcoxon's rule, as before: zero differences are dropped before ranking; `n` counts the rest.
  - Any caller that read a tiny p from null-ish data was reading the bug. Data where every pair moves the same way gets the same verdict as before (p = 2/2ⁿ, still tiny).
- **The paired Hodges–Lehmann estimate dropped zero differences**, biasing it away from 0. It is now the median of the Walsh averages of ALL paired differences, zeros included (Hollander & Wolfe; R's `wilcox.test` drops zeros for its estimate). It is computed by exact value-space selection in O(n log n), not by sorting the n(n+1)/2 averages. The result is the same double as the full sort. At n = 200 the Hodges–Lehmann bootstrap takes about 0.12 s, down from 6.3 s.
- **`pairedBootstrapCi` gains `statistic: 'mean' | 'hodges-lehmann'`** (default `'mean'`, unchanged). With `'hodges-lehmann'` it resamples pairs and reports the percentile CI of the paired Hodges–Lehmann estimate (PRD 41 C6.2), centred on that estimate. Still seeded with a fixed resample count. New type `PairedStatistic`.
- Regression tests: `src/contract/regression.wilcoxon.test.ts`. They cover null data (p = 1), all-positive n = 10 (p = 2/1024), the α = 0.05 critical values for n = 5..20, ties, exact vs normal at n = 50, the far tail without underflow, non-finite pairs, Hodges–Lehmann with zeros, the selection against a brute-force median (200 seeded inputs with ties, zero clusters and mixed scales), and the Hodges–Lehmann bootstrap with its cost.

## 2026.10.73

### Added — a review's versions are recorded when it runs and carried by the pack (`./knowledge`, PRD 41 §C9)

- **`MeasuredWith`** `{ extractorVersion: string; toolVersions: Record<string, string> }` and **`ScopeRecord.measured?: MeasuredWith`**: what the review at `lastDigest` was measured with (the extractor version and analyzer name → version; the packs stay in `ScopeRecord.packs`).
- **`ReviewArgs.measured?`**: a finished (not aborted) review stamps it on the scope together with `lastDigest`. `LocalSnapshotStore.write` drops a stored `measured` when a write records a `lastDigest` (moved or not) without one, so an unmeasured review never inherits the versions of the review before it (absent = unknown); a write without a digest (mid-run, aborted) keeps it.
- **BFKP: a new `MEAS` section (tag 14)** carries `scope.measured` (`extractorVersion`, then the tools in sorted order). SCOPE is closed, so this is a new tag: a reader older than this release skips it and decodes the scope unmeasured; a pack without it (every older pack) decodes with no `measured`. A MEAS without a SCOPE, a tool named twice (or `__proto__`), or trailing bytes is a `PackFormatError`; so is ENCODING a `measured` that is not all strings (a scope loaded from an unvalidated snapshot).
- **Why**: hosts stated their versions when they BUILT a pack, so a review queued offline across an extension upgrade was stored with the newer versions and compared as "the same". Regression: `src/contract/regression.scopeMeasured.test.ts`.
- Minor, non-breaking: optional fields and a new section tag only.

## 2026.10.72

### Added — FileFacts v3, FactRule and the incremental evaluator (`./knowledge`, PRD 41 WS4 phase 1, §B1/§B3/§B5/§B8.6)

- **`FileFacts` v3** (types for the Phase 2 tree-sitter / regex extractors): `symbols`, `imports`, `exports` (name, kind, signature hash), `entryPoints` (§C5.1, with the guard `chain` files), `calls` (callee, enclosing symbol, `awaited`, `inLoop`, count — no positions), `complexity`, `capabilityImports` (§C5.3), optional `testFacts` (§C8.2). Fact kinds `structure` / `body` / `content` (`FACT_KIND_FIELDS`), each with its own hash (`factKindHashes`); `canonicalFileFacts` sorts every array; `factsHash` is the content address; `readFileFacts` reads a v2 object as `factsVersion: 2` with empty v3 lists.
- **Composite extractor version**: `FACTS_EXTRACTOR_VERSION = 3`; `factsExtractorTag(stamp, language?)` composes family, version.revision, the language's grammar version and the EOL rule (`tree-sitter@3.0/typescript=0.23.2/eol-lf@1`), so a grammar bump owes only that language (`isFactsCurrent`); `extractorStampMeta` feeds `comparable()` (reason `tool-version-changed:grammar:<lang>`). Separate from `EXTRACTOR_VERSION` (6, the packs' `Extracted`), which is unchanged.
- **`FactRule`** (`defineRule`; `scope: file | neighbourhood | global`, `reads`, `hops` ≤ 2, `readsGuardChain`, `extraInputs`) and **`evaluateRules(rules, world, previous?)`**: verifying traces with early cutoff — a row reruns only when the read kind hashes in its scope (or a declared extra input's hash) moved; returns `{ rows, trace, findings }`. The trace is enforced: `derive` sees each file projected to its read kinds (`projectFileFacts`) and `extra` cut to its declared inputs. `reads: []` is allowed for a global rule reading extra inputs only (the knowledge rules). `knowledgeInputHash(k)` is the hash a host passes for the `knowledge` input (graph digest + registries + near-duplicate pairs). Canonical facts normalize their path fields, break sort ties on the whole item and are deep-frozen.
- **Fact graph**: `emptyFactGraph`, `updateFactGraph`, `buildFactGraph`, `factGraphDump` (sorted canonical JSON of manifest, objects and derived rows). The determinism oracle (500 seeded edit sequences, CRLF on the incremental side) asserts incremental dump === scratch dump.
- **The generic findings are one rule per file** under `knowledge/rules/` (cycle, clone-group, near-duplicate, partition-violation, duplicate-copy, unpartitioned, stale, god-module, possible-same), registered in `GENERIC_FINDING_RULES` / `KNOWLEDGE_FINDING_RULES`; `genericFindings` / `computeFindings` are the unchanged facade. `genericFindings` now emits near-duplicate findings before partition violations instead of interleaving them per edge (`computeFindings` sorts, so its output is unchanged).
- Minor, non-breaking: new names only.
- `Sha256.digest` zero-pads in one update instead of byte by byte (same digest, far cheaper per small hash).

### Added — the D13 consolidation primitives (`./stats`, PRD 41 WS15)

- **`sigmoid(z)`** (the stats module's numerically stable sigmoid; `fitting.ts` now uses it), **`logisticProbability(weights, bias, x)`** (σ(b + w·x), shape check left to the caller) and **`onlineLogisticStep(weights, bias, x, label, learningRate)`** (one SGD step on the log-loss, returns a new head). This binary head is float64 and engine-free on purpose; batch fitting stays in memory-engine's `LogisticModel`. Builderforce migrates onto these: prefetch calibration (scoring and its online update), the difficulty head's SCORING only (its training stays on the engine's injected trainer), and the pipeline router's sigmoid.
- **`wilsonInterval(successes, n, z = 1.96)`**: the Wilson score interval; n not > 0 (or NaN), or non-finite `successes`, is `[0, 1]`; a `z` that is not a finite positive number throws `RangeError`. Builderforce's replay impact / issue-cluster and canvas proportion copies migrate onto it.
- **`betaMoments(alpha, beta)`** (mean, variance). The learned-routing Thompson draw migrates onto it.
- **`BetaPosterior` gains a REQUIRED `variance` field.** Additive for every reader of `betaPosterior(...)`; code that constructs a `BetaPosterior` object literal itself must now supply `variance` (none does in this repo or Builderforce).
- **`ledoitWolfCovariance` moved to memory-engine** (`ml/classical/covariance.ts`, where the anomaly composite's Mahalanobis term fits on it) and is re-exported from `./stats` unchanged, with `CovarianceResult`. `./stats` imports it through the engine's NEW light subpath **`@seanhogg/builderforce-memory-engine/ml/classical`** (pure classical maths: no WebGPU, kernels, training loop, I/O or `node:` imports), never the engine root, so browser bundles that import `./stats` stay small. The engine is already a peer dependency of this package. A consumer of `./stats` must now have `@seanhogg/builderforce-memory-engine` installed, at a version that has the `./ml/classical` export. Regression: `src/contract/regression.statsEngineFree.test.ts` (the stats import graph reaches the engine only through that subpath, and the subpath never reaches the engine root).
- Additive: new names, one new required field on a result type.

### Fixed (`./stats`)

- **Thompson sampling is deterministic under its own seed.** `thompsonSample` / `thompsonRank` drew normals from a polar Box–Muller that cached its spare at module scope, so one caller's spare leaked into the next caller's schedule and the same seed could give a different pick. They now use the module's one stateless normal (`normalDraw`). Draws differ from before for the same seed. Regression: `src/contract/regression.thompsonDeterminism.test.ts`.

### Fixed (`./knowledge`, PRD 38 P4)

- **`encodeCoChange` never writes a line `decodeCoChange` would reject.** It drops an entry with an empty ref (or one holding a newline), a `together` that is not an integer ≥ 1 or exceeds `ofSelf`, or a `low` / `high` that is NaN, outside [0, 1] or with low > high. Before, one such entry voided the whole badge on read (and `coChangeHidden` with it). Encoder and decoder now share one line validator.

### Added — the caller's extractor key (`./knowledge`, PRD 43)

- **`extractorKey?: string`** on `ExtractFileArgs`, `PlanOptions` and `ReviewArgs`: an input the host's extractors read besides a file's bytes (agent-tools passes its tsconfig path-alias digest). A fresh extract is stamped with it (`Extracted.extractorKey?`), and the root's extractor entry records it (`{ id: 'extractorKey' }`; `ExtractorState.extractorKey?` / `extractorKeyNow?`). A cached extract made under another key — or under none when one is now given — is not reused, and a changed key owes every file like a version bump, so files whose bytes did not change still re-extract when the tsconfig did. `refreshPlan(detail, manifest, extractorKey?)` takes it for *Continue* (default: the plan's — a host must pass a freshly computed key; `''` is an explicit "no key").
- **A host pool echoes its own key.** `ExtractJob.extractorKey?` carries the requested key; the worker extracts with what it holds and returns the key it actually used in `ExtractJobResult.extractorKey?` (`extractJob(job, packs, workerKey?)` echoes `workerKey`, never the job's). A different echo is neither cached nor used (`EXTRACTOR_KEY_MISMATCH`, transient): the file stays owed until the pool has rebuilt its aliases.
- **A key-only change estimates no model calls** (the files re-extract; their judgements are re-anchored). A version upgrade keeps its estimate. An aborted run keeps the previously recorded key, so every file stays owed until a run under the new key finishes.
- **No key: unchanged.** Records and extracts without a key match a call without one, and nothing new is written. The extract cache and the owed state decide by ONE comparison (`isCurrentExtractor`: version and key; an empty key reads as none).
- Not carried by the BFKP pack: an extract that went through a pack reads as keyless, so a keyed host re-extracts it once.
- Minor, non-breaking: optional fields and an optional parameter only.

## 2026.10.71

### Added — predicted measures P4 co-change and P7 transitions (`./knowledge`, PRD 38)

- **`coChangePartners(commits, opts?)`** (P4): per file, the files changed with it — `{ ref, together, ofSelf, confidence = P(B|A), lift, low, high }`, with the confidence's credible interval — kept at support ≥ `COCHANGE_MIN_SUPPORT` (3) and lift ≥ `COCHANGE_MIN_LIFT` (2), at most `COCHANGE_MAX_PARTNERS` (8) ranked confidence, lift, ref. A commit over `COCHANGE_MAX_COMMIT_FILES` (50) files — its whole-repo `fileCount` when given, else its distinct refs — is excluded as bulk; the newest `COCHANGE_MAX_COMMITS` (5000) are counted (by parsed `at` when every commit is dated, else input order, oldest first). Deterministic in any input order.
- **`encodeCoChange` / `decodeCoChange`**: the ONLY writer and reader of the `coChange` badge string — a `v1` line, then `together\tofSelf\tlow\thigh\tref` per partner; decode gives `[]` for a missing or unknown version and anything malformed. **`coChangeRecallAtK`**: the accept measure, `{ recall, cases, skipped }` (recall@k on held-out commits; `skipped` = held-out files with no partners) or `{ status: 'insufficient-data' }`.
- **`applyCoChangeHidden`**: `buildGraph` now stamps `coChangeHidden` on files carrying a caller-stamped `coChange` badge: partners (that are graph nodes) sharing no live `references`/`links` edge either way, both ends rolled up to their file (symbol refs and out-of-root placeholders explain coupling). Absent when 0; cleared from a file without `coChange`.
- **`OUTLINE_BADGE_KEYS` gains `coChange`, `coChangeHidden`**, so the outline carries both.
- **Station transitions** (P7): `transitionsFromWeights`, `transitionsFromSequences`, `stationTransitions({ sequences?, weights })`, `transitionOf`, `mostLikelyWalk` (greedy per-hop argmax, not Viterbi). A table row is `{ source: 'traces' | 'references', transitions: StationTransition[] }`; `stationTransitions` picks per station (its trace row when it has trace hops, else its reference row). A hop is `{ to, p, k, n, low?, high? }`: trace hops carry the interval, reference hops (not observations) do not.
- **`./stats`: `rateInterval(k, n)`, `RATE_PRIOR` (0.5), `RATE_CREDIBLE_MASS` (0.9)**: THE interval of a shown rate — the equal-tailed 90% Jeffreys interval with the boundary rule (low 0 at k = 0, high 1 at k = n). Used by co-change confidence and trace hops.
- **`./stats`: `inverseRegularizedIncompleteBeta` (so `betaPosterior(...).quantile`) is Halley steps inside a bisection bracket**, instead of 100 fixed bisections: far fewer incomplete-beta evaluations per quantile. It stops when the Newton step is below 1e-10 relative to min(x, 1 − x), so quantiles near 0 or 1 keep their accuracy; a step landing on a bracket end counts as converged; and if the step cap is reached, bisection finishes the bracket, so an unconverged x is never returned. **Fixed:** the first Halley version (2026.10.70) discarded converged tail answers and returned wrong intervals for 7,019 of 34,967 sampled (k, n ≤ 5000), e.g. `rateInterval(4999, 5000).high` 0.90889 instead of 0.999965. Every interval now sits on its 5% / 95% quantile to within 1e-9 in I_x, matching 200-step bisection to 1e-6 on the n ≤ 5000 diagonals. `coChangePartners` computes intervals only for the kept partners (memoised per call) and counts pairs in a typed open-addressing table.
- Minor, non-breaking: new names only.

### Changed

- EXTRACTOR_VERSION 5 → 6, so cached code extracts re-run after the agent-tools code-pack changes (PRD 43 P0c).

## 2026.10.70

### Added — truncated analyses and the binary rule (`./knowledge`, PRD 41 WS2/WS6)

- **`CodeAnalysisSnapshot.truncated?: true`**: set when the analyzed scope was cut short. `analysisMeta` carries it (only when set), so `comparable()` gives reason `truncated` and `compareAnalysis` reports no `added` or `resolved` issues for a truncated side — an issue missing from a partial scan is never a fix. Hosts no longer wrap `compareAnalysis` for it.
- **`isBinaryBytes(bytes)`** is exported: THE binary rule (a NUL among the first 8192 bytes) `contentHash` uses, so a host hashing natively or sniffing raw bytes calls it instead of restating it.
- Minor, non-breaking: new names and an optional field only.

## 2026.10.69

### Added — symbol-level edges (`./knowledge`, `./knowledge/pack`, PRD 43 P0b)

- **Edge kinds `extends`, `implements`, `composes`, `uses`, `calls`** (`SYMBOL_EDGE_KINDS`, `isSymbolEdgeKind`, type `SymbolEdgeKind`): what a code pack says between two symbols. A target outside the root is a `src:` ref that `buildGraph` closes as a `missing` placeholder, as an unresolved import is.
- **`KEdge.sites?: CallSite[]`** (`{ path, line, column, order }`): a `calls` edge carries every call of its callee in the caller's body; `order` is the call's position among ALL the caller's calls, so a sequence shows the real call order. One deduped edge per (from, to, kind) — a repeated call is another site.
- **`dedupeSymbolEdges(edges, { maxPerSymbol, maxSites })`**, `MAX_SYMBOL_EDGES_PER_SYMBOL` (64), `MAX_CALL_SITES_PER_EDGE` (16), `compareCallSites`: the one dedupe/cap an extractor runs.
- **BFKP: a new `SITE` section (tag 13)** carries call sites; EXTR is unchanged. **Compatible both ways:** the five kinds are KNOWN to the reader as codes 12–16 but WRITTEN as strings (`WRITTEN_EDGE_KINDS` = the 11 legacy codes) until no older reader remains, and an older reader skips the unknown SITE tag (it decodes every edge without its sites). A pack written before this release decodes to the same pack and re-encodes to the same bytes.

## 2026.10.68

### Added — finding identity v2, lineage and comparability (`./knowledge`, PRD 41 §C3/§C9)

- **`Finding.anchor?` / `Finding.anchorKind?`** (`'symbol' | 'route' | 'package' | 'file' | 'group'`): the PRIMARY anchor the emitting rule names — never a line number, never the member set. `finding(…, idRefs?, anchor?)` takes a `FindingAnchor` (`{ anchor, anchorKind, snippet? }`; the snippet is hashed after `normalizeSnippet`), `refAnchor(ref)` builds one from a ref. Every generic finding sets one: cycle → its sorted-first member; clone-group → `cloneGroup:<badge>` (group), else its sorted-first member; near-duplicate → the sorted-first of the pair; partition-violation → `<from layer>-><to layer>@<from file ref>`; duplicate-copy → the copy's file; unpartitioned → `pack:<pack>`; stale → the stale source; god-module → the file; possible-same → the sorted-first entity. `id` is unchanged.
- **`identityOf(f, ruleVersion = 1): FindingIdentity`** (`{ id, anchor, anchorKind, members }`): anchor = `<kind>@<ruleVersion>:<anchorKind>:<primary>[~<snippet hash>]`. A rule that sets no anchor gets `defaultAnchorOf`: the sorted-first node ref, else `pack:<pack>`. Helpers: `composeAnchor`, `anchorWithSnippet`, `anchorKindOfRef`, `kindOfAnchor`, `normalizeSnippet`, `DEFAULT_RULE_VERSION`.
- **`matchLineage(before, after): LineageEntry[]`** — the ONE deterministic lineage matcher: exact id → `persisting`; same anchor → `changed` (`grew` / `shrank` / `moved`); same kind + anchor kind, ≥ 2 members both sides, Jaccard ≥ 0.5 (`LINEAGE_MIN_JACCARD`, `LINEAGE_MIN_MEMBERS`), greedy → `changed`; the rest `introduced` / `resolved`. Sorted by (after ?? before) id; input order never matters. A clone group gaining a member is now `changed (grew)`, not resolved + introduced.
- **`comparable(before, after): { comparable, reasons }`** over `ComparabilityMeta` (extractor, extractorVersion, contentHashRule, tools, scope, repo, branch, truncated, failed), with stable reason codes `extractor-mismatch`, `extractor-version-changed`, `content-hash-rule-changed`, `tool-missing:<tool>`, `tool-version-changed:<tool>`, `analyzer-failed:<tool>`, `scope-changed`, `repo-changed`, `branch-changed`, `truncated`.
- **Moved from Builderforce.ai agent-tools `codeAnalysis.ts`:** `AnalysisLocation`, `AnalysisIssue`, `CodeAnalysisSnapshot`, `CodeAnalysisComparison`, `normalizeAnalysis`, `compareAnalysis` (now also returning `reasons`; it delegates to `comparable()` via `analysisMeta`, plus `no-baseline` / `tools-incomplete`, behaviour unchanged). jscpd and knip issues gain an `anchor` (`ANALYSIS_ANCHOR_VERSION`); ids are unchanged. `identityOfIssue(issue)` gives an issue's `FindingIdentity`. `ANALYSIS_TOOL_COUNT` (3).
- Minor, non-breaking: new names and optional fields only.

### Added — EOL-normalized content identity and directory Merkle hashes (`./knowledge`, PRD 41 WS2 §B2 steps 0 and 4)

- **`contentHash(bytes)`**: lowercase hex sha256 of a file's bytes with CRLF and lone CR converted to LF when the bytes are text; binary bytes (a NUL in the first 8 KB, the rule of `isBinaryText`) are hashed raw. A Windows `core.autocrlf` checkout and a Linux checkout of one commit now hash identically; an LF-only file hashes exactly as its raw sha256 did. Byte-level, never decoded. **`CONTENT_HASH_RULE`** (`'eol-lf@1'`) names the rule.
- **The rule is recorded beside the extractor version, independent of it**: `ExtractorState.contentHashRule` (optional) is read from a `contentHash` record of the extractor entry. The rule never owes a file on its own: a host switching to `contentHash` already moves the hash of every CRLF file, so those re-extract by content (`contentChanged`, an extract-cache miss) and LF files keep their hash. An entry with no record owes nothing by it; only a RECORDED rule that differs from today's owes every file one re-extraction. `eol-lf@1` writes no record (the entry keeps its shape); a later rule will.
- **`merkleTree(files)`** → `{ root, dirs, entries }`: a directory's hash is sha256 over the canonical JSON of its `{ name, kind: 'file' | 'dir', hash }` entries, sorted bytewise; paths POSIX and NFC; the root's key is `""`. Any input order gives the same tree. **`changedPaths(before, after)`**: the changed, added and removed file paths, never descending into a directory whose hash is equal on both sides (O(changed)). Types `MerkleTree`, `MerkleEntry`, `MerkleKind`.
- **`ReviewPlan.merkleRoot?`** and **`PlanDetail.merkle?`**: `planDetail` hashes the planned files' tree; *Continue* (`refreshPlan`) keeps it.
- **ONE path normalization, and the plan never throws over a listing**: `normalizePath` (refs.ts: POSIX, no leading `./`, NFC) is used by the plan and by `merkleTree`, so plan paths are Merkle paths. `canonicalListing(entries)` skips a path that is empty or has an empty, `.` or `..` segment (`invalid-path`) and, of paths that collide once normalized (an NFC/NFD pair, a path listed twice, a path below a listed file), keeps the first by (normalized, listed) path bytewise and skips the rest (`duplicate-path`); `ReviewPlan.skipped[].reason` gains both. `isRootFilePath`. A re-spelled file keeps the source's spelling as **`PlannedFile.listedPath?`**: reads (`read`, `readTimeoutMs`, `hashOf`, a pool's `readByPool.path`) use it, identity uses `path`. `merkleTree` also rejects `.` and `..` segments.
- **`BASELINE_CONTENT_HASH_RULE`** (`'eol-lf@1'`) and **`contentHashRuleOf(recorded)`**: the ONE meaning of an absent rule record, used by the extractor entry and by `comparable()` — an absent `contentHashRule` and `'eol-lf@1'` are comparable.
- **ONE binary rule**: a NUL among the first 8192 BYTES. `isBinaryText` now applies it to the text's UTF-8 bytes (it counted 8192 UTF-16 code units, so a NUL after 5000 × `é` was binary to the text sniff and text to the byte sniff).
- Review fixes to finding identity: `anchorKindOfRef` splits refs with `fileRefOf`; `identityOfIssue` recomposes a legacy issue's anchor exactly as `normalizeAnalysis` writes it (the stored, 4000-character snippet's hash; `<file>#<name>` for symbols and packages); `matchLineage` keeps the minimum identity by (anchor, members) when an id repeats, so input order never matters; `compareAnalysis` reasons are sorted and deduped.
- Hosts: a `DirectorySource` that lists content hashes (and its `hashOf`) should hash with `contentHash`, so its listing agrees across OSes.
- Upgrading: plan paths are now NFC-normalized, so a root indexed by 2026.10.67 with NFD-named files re-keys those files once (the old NFD key is removed and the NFC key re-extracted), and their findings re-anchor once.
- Minor, non-breaking: new names and optional fields only.

## 2026.10.63

### Advisory folds of the working transcript (`./working`, PRD 45 §4.7 B6/B7)

- **`foldSupersededReads`** (B6): when an edit/write to path P succeeds at step N, every earlier `read_file` result for P in the model transcript becomes `"(read of P superseded by the edit at step N — re-read if needed)"`. A failed edit supersedes nothing; a read re-made after the edit is not superseded by it.
- **`foldRepeatedNarration`** (B7): assistant text preceding tool calls whose word-set overlap (Jaccard) with the previous such narration is ≥ 0.8 (`NARRATION_OVERLAP`) becomes `"(progress note)"`. A final answer and a turn without tool calls are never folded; a folded note does not become the comparison text.
- **`foldWorkingTranscript`** runs both folds over the working transcript a host sends the model. The folds are compression only: the run's own transcript and its trace keep every message at full fidelity.
- New exports on `./working`: `foldSupersededReads`, `foldRepeatedNarration`, `foldWorkingTranscript`, `supersededReadMarker`, `PROGRESS_NOTE`, `NARRATION_OVERLAP`.

## 2026.10.48

### Fixed (`./knowledge/pack`)

- **A relation leaf key no longer contains NUL.** `relationLeafKey` built `r:from␀to␀kind`, and Postgres rejects NUL in `text` and `jsonb`, so every pack with a relation failed. The key is now `r:` + `JSON.stringify([from, to, kind])`: printable and unambiguous. **The old key form is gone**; a leaf digest tree built from it differs, so both sides must run 2026.10.48.
- **The default decode caps fit a 128 MB Worker:** 24 MB decoded, 400,000 strings, 200,000 rows (were 64 MB, 2,000,000, 1,000,000). A client cuts its packs below them.

### Added (`./knowledge/pack`)

- **`parseRelationLeafKey(key)`**: the one inverse of `relationLeafKey` (null for anything else). The hand-written `split('\0')` parsers are removed.
- **`bucketDigest(leaves)` and `rootDigestOfBuckets(digests)`**: the two halves of `manifestTree`, exported so a server can keep bucket digests and recompute only the buckets a pack touched. `manifestTree` is now built from them (same digests as before for equal keys).
- **`decodePack` and `peekPack` accept the ordered parts of a split pack.** The parts are inflated as ONE stream instead of being joined first, so the compressed pack is never copied.

## 2026.10.47

### Added

- **Contract tests** (`src/contract/`):
  - an export snapshot per subpath (removing or renaming an export fails as a breaking change);
  - compile-time type contracts for the shapes consumers read (`check:contract-types`, in CI);
  - a check that every `exports` path exists in `dist/`;
  - pack determinism.
- **One `regression:` test per bug fixed in 2026.10.46.**
- **`encodePack({ stats })`** reports encoded size and its share of the equivalent JSON.
- **`DirectorySource.hashOf`** (optional).

### Fixed

- The in-thread read now checks the planned hash. A source that gives `DirectorySource.hashOf` (the function behind its `list()` hashes) has the text it read hashed once; a mismatch fails the file with "changed since plan", stores nothing under the planned hash and leaves the file owed. A pool result whose own hash differs from the plan fails the same way. 2026.10.46 claimed this check, but only the host worker made it.

## 2026.10.46

### The map is complete in minutes; judging follows (`/knowledge`, PRD 41 A10)

- **Two passes.**
  - `ReviewArgs.mechanical` reads, extracts and writes every owed file with no model call.
  - `ReviewArgs.only` judges a given list of files in the order given.
  - `ReviewReport.awaitingJudge`, `awaitingJudgeCount` and `judgedFiles` say what is still owed.
  - `orderForJudging` ranks entry points and manifests, then inbound references, then recently changed files.
- **Per-job deadlines.**
  - A read times out after 5 s and an extraction after 10 s (`timeouts`); a timed-out file is a `failed` step and the run goes on.
  - A file whose bytes no longer match the planned hash fails with "changed since plan" and stays owed.
  - `deferRead` and `readAhead` let a pool read its own files, 32–64 ahead.
- **A judge failure is not a judgement.** A timeout or network error leaves the section owed. Five failures in a row stop judging for the run (`judgeStopped`).
- **The extract cache leaves the snapshot.**
  - `LocalSnapshotStore` takes an `extractedLog` port: an append-only, content-addressed log, compacted on load.
  - An old snapshot's cache migrates into the log on load, and old snapshots still read.
  - Reads no longer wait behind a checkpoint.
  - `write` and `markStale` are incremental.
  - New `extractedEntries()`.
- **Run model.**
  - `ReviewPhase` gains `mapped`.
  - `ReviewStep.parts` splits read, cache lookup and pool time.
  - `slowestSteps` lists the slowest steps.
  - Run failures are kept in chunks (`failuresOf`, `failureTotal`).

### Sync is one compact pack (`/knowledge/pack`, PRD 41 A11)

- **The BFKP v1 codec**, `encodePack` and `decodePack`. It uses a front-coded string table, raw 32-byte hashes, columnar sections, varints, deflate-raw and a CRC-32 trailer. The bytes are deterministic and lossless. Pack size is at most 10% of the same rows as JSON.
- **Large packs.** `splitParts` and `joinParts` split a pack into 8 MB parts. `decodePack` limits stop a decompression bomb.
- **Delta helpers.**
  - `manifestTree`, `differingBuckets` and `leafDelta` reconcile through 4,096 buckets.
  - `diffEntry` and `applyEntryDiff` send only the nodes and edges that changed in a re-extracted file.

### Systems

- An edge from a file to a missing node in another system gets no partition verdict.
- Ignore globs honour backslash escapes.

## 2026.10.45

### A folder of many systems reads as many systems (`/knowledge`, PRD 41 A9)

- **Systems on file nodes.** `BuildGraphInput.systems` (`GraphSystem[]`) places each file in its deepest system and app: `KNode.system`, `KNode.app`, and `KNode.copyOf` for a stray copy of another system. The graph carries `meta.systems` with per-system file counts and repo-graph read/skip tallies; the outline carries the same per file, so a truncated graph keeps them.
- **No layer verdict across systems.** An edge between files of two different systems gets no partition verdict, so `partition-violation` is computed within a system only.
- **`duplicate-copy` finding.** A system recorded as a copy of another yields a `warn` finding `{ copy, original, similarity, reason }`.
- New exports: `GraphSystem`, `GraphApp`, `GraphReadSkip`, `placeInSystem`, `crossesSystems`.

## 2026.10.44

### A review is a run you can watch, and it runs in parallel (`/knowledge`)

- **No single file ends a review.** An extraction that throws is counted in `ReviewReport.extractErrors` and listed in `ReviewReport.failures` (`{ path, phase, reason }`, read errors and judge errors too); the file keeps its prior knowledge and manifest hash, so the next review retries it. A judge that throws leaves that file's sections unjudged. Only an abort or a local store write error ends a run.
- **`ReviewArgs.onStep`** emits one `ReviewStep` (`{ path, phase, ms, outcome: ok | cached | skipped | failed, reason?, lane? }`) per file per phase.
- **A file whose judging fails as a whole is left exactly as it was.** When every model call for a file fails (401, 429, network) or judging throws, nothing of it is written or marked stale: prior facts, manifest hash and owed state stay, and the next review retries it. The failure carries the error (`judge: 429 rate limited`). A budget cut, or some calls failing, keeps the older *Continue* behaviour.
- **`ReviewArgs.extractPool(job, signal)`** hands extraction to a host pool (e.g. `worker_threads`). The `ExtractJob` is plain data; `extractJob(job, packs)` is the pure worker-side entry (returns `{ extracted, sections? }`) and runs the same extractor as the in-thread default. With a pool the main thread never parses: the worker returns the sections when the file will be judged. A result without the file's exact `sourceRef` fails that file's extraction. With a pool, `concurrency` is the pool width.
- **`ReviewArgs.judgeConcurrency`** (default 4, never wider than `concurrency`) judges that many files at once. Each file's model calls are reserved from the budget in plan order and ONE writer applies results in plan order (and writes the extract cache), so the stored bytes equal those of a one-file-at-a-time review.
- **`ReviewArgs.maxModelCalls`** (default 6) caps model calls in flight across ALL files with one shared AIMD limiter (`createModelLimiter`): a rate limit halves it, 20 successes grow it by 1.
- **Abort.** Files whose work completed are still applied; an abort that lands while the writer is mid-file ends the run at that file. A thrown error stops every queued and in-flight call before it propagates.
- **`startRun` / `applyRunEvent` / `runRate` / `runEta`** (`reviewRun.ts`): a pure recorder that folds progress, step and end events into a `ReviewRun` (phases, lanes, the last 200 steps, every failure) for a host to persist and draw.

## 2026.10.43

### One list of external service ids (`/knowledge`)

- **`EXTERNAL_SERVICE_IDS` and `ExternalServiceId`** name the outside services a file can import: postgres, kv, llm, github, stripe, mail, slack and oauth. Extractors and viewers type against this one list, so the `externals` badge and the names a viewer shows for it cannot drift apart.

## 2026.10.42

### Outlines carry the externals badge; extractor version 3 re-extracts stored reviews (`/knowledge`)

- **A truncated graph's outline keeps the `externals` badge** (`OUTLINE_BADGE_KEYS`), so consumers of the outline see a file's external dependencies. Unlisted badges are still dropped.
- **`EXTRACTOR_VERSION` is 3**: stored reviews re-extract unchanged files once (no model calls); only sections whose text changed are re-judged.

## 2026.10.40

### Shell scripts and code samples are no longer read as wiki links (`/knowledge`)

- **Script files (`.sh`, `.bash`, `.zsh`, `.ps1`, `.bat`, `.cmd`) are never documents** in a knowledge review, so `[[ -f x ]]` tests produce no bogus missing-link nodes.
- **`[[Name]]` inside fenced blocks, indented code blocks and inline code is ignored** in markdown.
- **One fence scanner** (`ingest/fences.ts`) serves the markdown parser and the link scanners: `~~~` and longer fences, fences in list items and blockquotes, and unclosed fences are handled the same in both. Markdown and reference links inside code are no longer edges either.
- **Indented code** counts only in markdown, not after a list item, and not in plain text.
- **`EXTRACTOR_VERSION` is 2**: stored reviews re-extract unchanged files once (no model calls) and drop the bogus link nodes; only sections whose text changed are re-judged.
- **The markdown parser keeps a section's first-line indentation** (leading blank lines and trailing whitespace are still trimmed). This also affects the non-knowledge ingest pipeline: a chunk that opens with an indented line re-embeds once.

## 2026.10.39

### A knowledge review reads and extracts files in parallel (`/knowledge`)

- **`reviewDirectory` prefetches each changed file's read and extraction with bounded, order-preserving concurrency** (`ReviewArgs.concurrency`, default 8, clamped 1–32). Judging, store writes, stale marks and the manifest stay in file order, so the stored result is identical at any concurrency.
- **Files with identical content extract in file order**, so the content-hash extract cache keeps every file's entry.
- **An abort ends the run at a file boundary.** Read-ahead is discarded, and started work settles before the review returns. `concurrency: 1` reads strictly one file at a time.
- **Only a failed read counts as a read error.** A throw while checking or extracting a file surfaces from the review, as before.

## 2026.10.38

### Parallel judging that honours an abort (`/knowledge`, `/ingest`)

- **`judgeSections` and `compareClaims` run on a bounded pool**, and knowledge analyzers run in parallel with per-pack failure tolerance: one pack failing no longer fails the others.
- **`docsExtract` caps the section ref slug length**, so a long heading no longer yields a ref over the 512-character bound.
- **`runPool` surfaces the first error and stops scheduling.** A failed or aborted worker no longer leaves the pool starting new items; the first error is rethrown once in-flight work settles.
- **`compareClaims` marks unfinished pairs skipped.** Pairs still in flight or not yet started when an abort lands are marked skipped, and `aborted` is set when the abort arrives before the last pair completes.

## 2026.10.37

### A reloaded chat's model reads its fold note (`/working`)

- **`windowed` keeps a leading consolidation marker.** A reloaded seed starts with the saved fold marker, an assistant row, and the window used to walk forward to the first user row and drop it. The model then never read the fold note after a reload: the durable marker only saved a re-summary. The marker now stays in front of the window.

## 2026.10.36

### A review of a large folder no longer rewrites its snapshot per file (`/knowledge`)

- **`KnowledgeStore.batched(work)`** runs many mutations as one unit: inside it a store may hold persistence back, `flush` makes everything so far durable, and the store is durable when `work` settles. `LocalSnapshotStore` implements it with a checkpoint at most every `checkpointMs` (default 30 s). `reviewDirectory` runs as one batch, so a review writes its snapshot a bounded number of times. Before this, each file rewrote the whole snapshot: 16.4 GB written over 2,340 files for a 5.8 MB snapshot. Outside a batch, each mutation still persists before it resolves.
- **`KnowledgeStore.preloadExtracted(hashes)`** is a hint that lets a remote store fetch the extracted cache in bulk. `reviewDirectory` calls it once, with the distinct changed hashes, before the per-file loop.
- **A review stores everything it produced, durably, before it saves any manifest.** The contradiction relations from the compare phase used to reach the store only after the manifests, so a crash there lost them while the manifests said the files were done. This also applies to a store without `batched`.

## 2026.10.35

### Index membership and partition severity (`/knowledge`)

- **`KnowledgeIndex.has(id)`** says whether a doc with that id is indexed. A host that adds provisional cards for a compare can now skip claims it already holds. Before this, a host could only see whether `size()` grew, and re-upserting an indexed claim replaced its card (label, sections and entity keys) with the raw claim text.
- **`partitionSeverity(verdict)`** is exported from `/knowledge`: an `upward` edge is an `error`, a skipped layer a `warn`. `genericFindings` uses it, so a host that re-judges a partition violation from its own edge applies the same rule.

## 2026.10.34

### Claim text is bounded to 3 lines again (`/knowledge`)

- **`clampClaim` bounds the claim text to `MAX_QUOTE_LINES` lines as well as `MAX_CLAIM_TEXT_CHARS` characters.** 2026.10.33 bounded the text by length only, so a model claim whose terms spanned many lines passed whole. The privacy rule is that fact text and quote spans are each at most 3 lines. Single-line judge output still passes unchanged. The quote keeps its own 3-line, 300-character bound, and `clampClaim` stays idempotent.
- **README.** The `/knowledge` section documents the review flow:
  - planning, including `PlanOptions.compare` and `force`;
  - the manifest keys a host persists;
  - `similar(ids, texts?)`;
  - single-file re-extraction;
  - the privacy bounds;
  - a minimal host example.

## 2026.10.33

### Directory review closes the PRD 38 audit (`/knowledge`)

2026.10.32 already carried part of this work without a changelog entry. This entry covers every `/knowledge` change since 2026.10.31.

**What a review now does**

- **Extractor upgrades are tracked per file.** The `knowledge:<root>:extractor` manifest entry holds the extractor version plus the files still owed a re-extraction (`owed:<path>`, with the calls each still costs).
  - Every run records it, including runs that abort.
  - A file a run leaves unfinished stays owed until it completes: cut by the budget, a failed judge call, a read error, or an abort before it.
  - A permanently unreadable file is the only file re-read; the rest of the root is not re-processed.
  - On upgrade from 2026.10.32 or earlier every file is owed once. Unchanged sections re-anchor for free; only new sections, such as the text before the first heading, cost a call.
- **The estimate tracks what a run spends.** `planDetail` and `planReview` count owed files at their recorded cost, plus one call per file while an upgrade is pending. They also count the compare calls for claims waiting to be compared.
  - New `PlanOptions.compare` (default `true`). A host that will not pass `similar` must pass `compare: false`, or the estimate counts compare calls that never happen.
  - New `PlanOptions.force` re-reviews every file, unlike a fake empty manifest, which loses removed files and the compare backlog.
  - `refreshPlan` lets *Continue* reuse a confirmed plan without re-walking the directory.
- **Claims awaiting comparison keep their order and survive runs without the ports.** The backlog is trimmed only when a pack asks for contradictions and the compare actually ran. It is capped at 2000, oldest dropped first, and the order survives a manifest that comes back sorted by id. Only packs with `judgement.contradictions` queue claims.
- **`similar(ids, texts?)`.** The port now receives each pending claim's text, so a host need not re-read facts to embed them. A port that takes only `ids` keeps working.
- **Read errors never retire a file.** `ReviewReport.readErrors` counts them; the file's knowledge and manifest hash stay as they were.
- **Docs pack.**
  - Reference-style links are followed.
  - `[[wiki]]` links resolve by name anywhere in the root; links outside the root stay as broken links.
  - The text before the first heading is a section (`#~preamble`).
  - Nested `.gitignore` files apply to their own folder.
  - PDF and Office files are reviewed only when a host parser claims their media type.
- **Stale and contradiction findings.** Relations and model facts on a deleted or changed source show as stale. A new `contradictionRule` finding names both sections.

**New exports**

- `extractFile`, `extractFileDetailed`, `knownKeysOfEntities` (with the types `ExtractFileArgs` and `FileExtraction`) re-extract one file the way a review does. They are for a host watching edits.
- `refreshPlan`, the `ExtractorState` type, `EXTRACTOR_VERSION`, `extractorManifestKey`, `compareManifestKey`.
- `clampQuote`, `clampClaim`, `MAX_QUOTE_LINES`, `MAX_QUOTE_CHARS`, `MAX_CLAIM_TEXT_CHARS`: the privacy bounds a server applies to stored claims. `clampClaim` is idempotent and passes judge output through unchanged.
- `oneLineLabel`, `finding`, `nameResolver`, `aboutTargets`, `ignoreSourcesOf`, `isDocumentPath`, `resolveDocument`, `contradictionRule`.

**Breaking for hosts**

- `IGNORE_FILES` is no longer exported.
- `ReviewReport.readErrors` and `PlannedFile.owed` are required fields. `PlanDetail` gains `extractor` and `carried`.

## 2026.10.32

### Extra headers on the chat client (`/wire`)

- **`ChatClient.headers`.** An optional map of extra request headers a gateway needs, such as tenant or run attribution. `chatComplete` and `chatStream` send them on every request. They are spread first, so they cannot override `Content-Type`, `Authorization` or `Accept`.

## 2026.10.31

### Fact authors are user ids (`/knowledge`)

- **`StoredFact.createdBy` is a `string`.** It used to be a number, but platform user ids are 36-character strings, so a store could not carry the author through. Hosts can now show Delete to a fact's author as well as to admins.

## 2026.10.30

### Small knowledge indexes skip the graph (`/retrieval`, `/knowledge`)

- **Below `exactBelow` cards there is no graph.** The new `IndexParams.exactBelow` defaults to 20000. Below it, `compact()` only quantizes, fixes the scale and names the state; it builds no HNSW. The dense tier then scans every int8 code with an exact integer dot product, keeps the best `k × rerankFactor` (ties by id) and runs the same float rerank as before. An index of a few thousand cards now compacts in a fraction of the CPU, which is what a Worker needs, and its dense results are exact rather than approximate. At or above the threshold nothing changes; `exactBelow: 0` always builds the graph.
- **`similarPairs` without a graph.** In exact mode every pair is scored while there are at most `EXACT_PAIR_BUDGET` (250,000, about 700 cards). Above that, cards are bucketed by the signs of fixed code dimensions in 8 tables, each card is paired with the next 32 members of its bucket, and scoring stops at the budget. The cost is bounded whatever the size, and the result is still a pure function of the state.
- **`lean` applies to graph mode only.** It saves nothing without a graph to walk, so exact mode keeps every code and ignores it.
- **The mode is part of the state.** `digest()` covers `exactBelow` and the mode, so digests differ from 2026.10.29's for the same cards. `storage()` reports `mode` (`'exact'`, `'graph'` or `null`). `IndexMode` is exported.
- **Serialized format version 2.** It adds `exactBelow` and the mode. Version-1 blobs still load: as a graph, with `exactBelow` 0, so a later `compact()` keeps building the graph they were made with.

## 2026.10.29

### The knowledge graph (`/knowledge`)

- **Knowledge is a structure of memory.** A fact alone is a memory. A fact connected to other facts, and to the sources it came from, is knowledge.
- **`buildGraph`** joins a directory's extracted structure (computed, cached by content hash, never stored) with stored `model`, `human` and `agent` facts and relations.
  - Importance is a deterministic PageRank.
  - Partitions give each edge a verdict: `same`, `allowed`, `upward` or `skips`.
  - Output is bounded: by default 400 nodes are kept, plus every focus node, finding node and changed node with their neighbours, and the rest fold into areas.
  - The output is byte-identical for equal input in any order, and is named by `graphDigest`.
- **`reviewDirectory` / `planReview`** review any directory through the one `ingest` pipeline.
  - **Planning:** a walk plus a manifest diff; unchanged files are never read.
  - **Extraction** goes through each pack's parsers, and analyzers run where the pack has them.
  - **Entity resolution:** deterministic keys merge entities; near-duplicates become `possible-same` findings, never merges.
  - **Judgement:** model judgement (claims, entities, contradicts/agrees) is budgeted, at 200 calls by default, and schema-validated.
  - **Staleness:** model facts are anchored to the content hash they were judged from and go stale when it changes. On re-review, sections whose hash is unchanged keep their claims.
- **`traceGraph` / `toMermaid`**: deterministic path traces, such as a layer sequence. **`computeFindings`**: cycles, clone groups, near-duplicates, partition violations, the unpartitioned share and stale facts, each with a `requestKey` for a fixed fix request. **`toCards`**: one index card per node.
- **The docs pack (`DOCS_PACK`).** The builtin markdown, HTML and plain-text parsers gain an optional `extract` on `DocumentParser`. It produces sections, `contains` edges, relative and `[[wiki]]` links, mentions and front-matter keys, plus broken-link and orphan findings. `hashText` moved to `ingest/hash.ts` and is re-exported unchanged.
- **`localSnapshotStore`**: a `KnowledgeStore` over a pluggable persistence port, for folders that are not linked to a project.

### One total order for every ranker, and an insertion-order-free HNSW (`/retrieval`)

- **`compareHits`** (`retrieval/order.ts`) orders by score descending, then id ascending. Scores are quantized first: cosine to 1e-4 (`DENSE_SCORE_QUANTUM`), BM25 / RRF to 1e-6 (`LEXICAL_SCORE_QUANTUM`), so float noise cannot flip a near-tie. `compareDenseHits`, `compareScoreThenId`, `compareIds` and `quantizeScore` are exported.
- **Every ranker uses it.** This covers `bm25Search`, `reciprocalRankFusion`, `fuseHybridArms`, `mmrSelect` and both MMR wrappers, `denseSearch`, `HnswIndex`, `hybridRetrieve`, `SemanticRecall` and `MemoryVectorStore`. Equal scores used to keep input order; they now come back in id order. `mmrSelect` takes `idOf` and `quantum`; without `idOf`, the candidate's position is its id.
- **HNSW levels come from the id.** `levelOf(id, M)` is a geometric draw from the id's sha-256, not from a sequential RNG. `HnswIndex.canonicalBuild` inserts in id order, so the same (id, vector) set gives the same graph in any input order, and `denseSearch` uses it. `HnswOptions.seed` is kept but no longer affects anything. Vectors may be any numeric array, including int8 codes. `graph()` exposes the built layers.

### The deterministic knowledge index (`/retrieval`, `/knowledge`)

- **`createKnowledgeIndex` / `loadKnowledgeIndex`** build a LEANN-style index over cards. Search is a cascade: exact keys first, then BM25 with a code-aware tokenizer (`codeTokenize`), then a dense graph search over int8 codes with integer dot products. The dense candidates are reranked with float vectors recomputed through a hash-keyed LRU, and the tiers are fused with RRF.
- **Storage.** The graph's base layer is pruned with high-degree-preserving pruning and every layer is stored as CSR. Codes are int8, with one symmetric scale fixed at the first compaction. Lean mode drops non-hub codes and recomputes them on the search path.
- **Determinism.** `compact()` is a canonical rebuild, and `digest()` (sha-256) names the state, so a result is a pure function of `(digest, query, opts)`. `serialize()` gives a versioned binary form.
- **No silent fallback.** With no embedder, or one of another fingerprint, the dense tier is absent from `tiers()` and from hits. `compact()` then re-embeds every card under the new fingerprint.
- **More.** `expand` adds graph neighbours to the hits, and `similarPairs` returns deterministic near-duplicate pairs. `sha256` / `sha256Hex` / `Sha256` are a synchronous, pure-TS SHA-256.
- **`./knowledge` subpath export.**

## 2026.10.27

### Code maps: one size floor, a recallable root area, and the read side (`/working`)

- **The 3-file minimum applies to every run.** `consolidate` returns `null` unless the run touched at least `MIN_CONSOLIDATED_FILES` distinct files, counting changed, deleted and read together. Before, a run that changed even one file always wrote a map, so a one-line fix kept re-dating its directory's map. `ConsolidateOptions.minFiles` overrides the floor.
- **Root files have a recallable area.** A root-only run is still filed under `codemap:(root)`, now exported as `CONSOLIDATED_ROOT_AREA`. The new `areaOfPath` resolves a root-level file to that same area, so a reader can match it.
- **Reading a stored map.** `consolidatedFiles(content)` lists the files a map names, never a deletion. `withoutConsolidatedFiles(content, paths)` drops changed files and keeps the rest, returning `null` once nothing is left. With these a store can anchor a map to its files and, when one changes, drop just that file instead of hiding the whole map.
- **Choosing maps for a run.** `consolidatedFactsFor(facts, areas, max?)` keeps the maps whose area overlaps the run's areas, most specific first. `areasOfPathsIn(text)` gives the areas of the repo-relative paths a text names. `areasNamedIn(text, areas)` finds the stored areas a request names by word, for a request that names no path. `consolidatedArea(key)` and `MAX_RECALLED_MAPS` are exported. `CONSOLIDATED_KEY_PREFIX` moved to `codemapAreas.ts`, and its export from `/working` is unchanged.

### Chunked history windowing keeps the cache prefix stable

- **`windowed` drops old turns in chunks.** Over `HISTORY_WINDOW` messages or `HISTORY_TOKEN_BUDGET` tokens, the front of the history jumps to the next fixed cut point (a quarter of the limit, counted from the transcript's start), so it stays put for many turns instead of sliding by a message or two on every one. Before, every turn changed the request's prefix and no provider prompt cache could hit past the system prompt. The window still starts on a user turn and never drops the latest one. `HISTORY_WINDOW_DROP_CHUNK` and `HISTORY_TOKEN_DROP_CHUNK` are exported from the module.

### Docs: the volatile-tail rule

The README now documents where `WorkingMemory.brief()` goes: in the `<run-state>`-tagged `volatileTail`, last, built per request, never persisted into the transcript, and never in the system prompt. A host whose SDK only offers transcript-persisting insertion points, such as the Claude Agent SDK's `PostToolUse` `additionalContext`, should not use `brief()`. It also covers code maps: `consolidate`, `mergeConsolidated`, the size floor and the root area.

## 2026.10.26

### Consolidation markers never drop history; long transcripts summarize in chunks

- **An auto marker whose `keepFromId` cannot be found is ignored.** This happens when the row was deleted, or when a merge or sync re-inserted the history under new ids. `scopeToConsolidation` then falls back to the previous marker, or the whole list. Before, it read the marker as manual and dropped every message between `keepFromId` and the marker that the note never held.
- **`summarizeTranscript` reads at most `TRANSCRIPT_SUMMARY_INPUT_TOKENS` (48k) per call.** A longer transcript, such as a whole long chat on "Consolidate" or a first fold over a big seeded history, is summarized chunk by chunk, each chunk folded onto the note so far. A single message larger than the budget is clipped. A failed chunk returns null, never a note that skipped part of the history. `summaryChunks` is exported.
- **The fold note says "the earlier part of this conversation"** instead of a transcript-entry count, which was misleading once the note is persisted and shown to a reader.
- `CONSOLIDATION_META` is frozen. The fold's internal helpers (`compactTailStart`, `pinnedDirectiveIndex`, `assembleCompacted`, `verbatimStart`, `compactTailStartForBudget`, `COMPACT_TAIL_TURNS`) are no longer exported from `/working`.

## 2026.10.25

### The working transcript, its fold and consolidation markers (`/working`)

The context logic every Builderforce run uses moved here from `brain-embedded`. This is now its one tested home.

- **`buildWorkingTranscript` and the window.** This covers the drop-oldest window anchored on a user turn and the incremental auto-compaction fold: the token-sized tail, the active directive re-pinned, and nothing left in neither the note nor the tail. The budgets ship alongside (`HISTORY_TOKEN_BUDGET`, `COMPACT_TAIL_TOKEN_BUDGET`). It is generic over any OpenAI-style message. `onFolded` now receives `{ droppedMessages, note, coveredEnd }`, so a host can persist the fold.
- **`summarizeTranscript`.** This is the one summarizer prompt that every fold, hand-off note and "Consolidate" compresses with. The model call is injected (`SummaryCompletion`).
- **Consolidation markers.** Manual markers cover everything before them. **Auto** markers, a persisted fold, carry `keepFromId`. `scopeToConsolidation` seeds the next run from the note plus every message from that id on. `foldKeepFromId` maps a fold's transcript cut to that id: exact at a persisted message, conservative otherwise, so nothing is lost.

## 2026.10.84

### Durable memory storage (schema v3)

`MemoryStore` no longer talks to IndexedDB directly. Every operation goes through a
`ScopedFactRepository` unit of work over a narrow `FactStoragePort`, with two durable
adapters: `IdbStorageAdapter` (browser / webview) and `NodeFileStorageAdapter` (Node:
one fsynced JSON document replaced atomically).

- **Writes resolve on commit.** A `remember` resolves only once its transaction has
  committed, and rejects on abort. Nothing is half-written.
- **Scopes.** Each fact lives in an explicit `MemoryScope` partition
  (account / tenant / project / repository / chat). The default is the unbound scope.
  Unbound record ids are the bare key, so existing data stays where it was.
- **Durable identity.** Every record carries `revision`, `opId` and `provenance`.
  `rememberCas` does a compare-and-set write.
- **Opt-in sync (`sync: true`).** Turns on a sync journal, tombstones and
  `pendingSync`. Facts that have not synced are never evicted by `maxEntries`.
  `markSynced` acknowledges operations and removes them from the journal. With sync
  off (the default) nothing is journaled.
- **Cross-context invalidation.** The IndexedDB adapter uses a BroadcastChannel and
  the node-file adapter polls the file. Either way, a write from another tab or
  process clears this instance's recall caches. The channel opens on the store's
  first operation and is `unref()`ed where the runtime supports it (Node), so a store
  that is never closed does not keep the process running.
- **Concurrent writers on one node-file database.** A read-write transaction holds
  an exclusive `<file>.lock` across refresh, mutate and persist. A lock is reclaimed
  only when its owner's PID is dead, never because it is old. The wait is bounded and
  rejects with `MEMORY_UNAVAILABLE` if the lock does not free up.

#### Migration

IndexedDB databases are upgraded on first open (`DB_VERSION` 3). No action is needed.

- **v1 → v3:** facts keyed by the raw key are copied into the scoped record shape
  in the unbound partition. Their `seq` is kept, they get `revision` 1 and
  `opId` `migrated:v1`, and none are pending sync. The copy runs inside the upgrade
  transaction, so a crash rolls it back.
- **v2 → v3:** adds the `byKey` and `byTag` (multi-entry) indexes on `facts`.
  Stored records are not rewritten, so timestamps, TTLs, tags and content are kept
  exactly. Until a database has the indexes, lookups fall back to a scan.
- The `tombstones`, `journal` and `meta` stores are created if missing.
- Journals written by pre-release builds of this storage layer hold rows already
  marked synced. The next `markSynced` call removes them.

### Error contract

- `MemoryStorageError` now **extends `SSMError`**. Its `code` is the public SSMError
  code, and the storage-specific code moves to the new `storageCode` field:

  | `storageCode`         | `code`               |
  |-----------------------|----------------------|
  | `STORAGE_UNAVAILABLE` | `MEMORY_UNAVAILABLE` |
  | `STORAGE_ABORTED`     | `MEMORY_UNAVAILABLE` |
  | `STORAGE_CONFLICT`    | `MEMORY_CONFLICT` (new `SSMErrorCode`) |

  This means a store with no IndexedDB still rejects with
  `SSMError { code: 'MEMORY_UNAVAILABLE' }`, as it always did. Use
  `isStorageConflict(err)` to detect a CAS conflict.

### Recall

- New option `minRelevance` (0..1, **default 0 — off**). Hits that score below it
  are dropped by `recallSimilar*` and `recallRanked` / `recallHybrid`. The default
  keeps the existing behaviour: recall returns its best-ranked hits even when the
  overlap is weak. Opt in (e.g. `minRelevance: 0.05`) if you would rather get
  nothing back than a zero-overlap match. Note that hybrid scores use the
  reciprocal-rank-fusion scale (about `1/60` per list), so pick a hybrid floor with
  that in mind.

### Hand-off packing (`/handoff`)

- `packHandoff` keeps only the **leading** run of system messages as the prefix.
  System messages later in the conversation stay where they were (in the tail, or
  dropped with the middle) instead of all being moved to the front.
- The note that replaces the dropped middle is sent as a `user` turn when an
  assistant turn follows it, and as an `assistant` turn before a user turn. Roles
  always alternate, so the result never has two assistant turns in a row.

## 2026.10.83

### Fixed — the drop-oldest window now cuts INSIDE a long run (`./working`, chat #128305)

- `windowed` clamped its cut at the last user turn, so within one run nothing after the prompt was ever dropped: with the
  fold's summary timing out, a VS Code run's prompt grew from 31k to 191k tokens, the 64k `HISTORY_TOKEN_BUDGET` never
  applying. Once over the budget, the run's older tool results now become one-line stubs
  (`[result elided: <tool> <target>, N KB — re-read if needed]`); the user turn, every assistant turn, plan/ledger
  results, answered `ask_user` results, small results and a ~40k (`COMPACT_TAIL_TOKEN_BUDGET`) verbatim tail are kept, and no row is removed, so a
  call is never split from its result. The cut moves in 16k (`HISTORY_TOKEN_DROP_CHUNK`) steps counted from the run's
  start, so the prompt prefix changes once per chunk of new work.
- `buildWorkingTranscript`'s other fallback — a memo already held and the next summary failing — applies the same cut to
  the note's verbatim remainder, which also grew without bound.
- `stillInWorkingContext` reports an elided result as gone, so a host's read cache replays it instead of pointing the
  model at a stub.
- New exports: `elideRunResults`, `elidedResultStub`, `MIN_ELIDED_RESULT_TOKENS`, type `RunElisionBudget`.
- Regression tests: `src/contract/regression.inRunWindow.test.ts` (a synthetic 40-turn run: ~182k → ~38k history tokens).
- Minor, non-breaking: same signatures; `windowed` may now return shallow copies of elided tool rows.
