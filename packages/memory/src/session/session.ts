/**
 * session.ts – MambaSession: the single entry point for all session-layer functionality.
 *
 * MambaSession is a facade over MambaCode.js that collapses the 8-step
 * async setup sequence into a single `MambaSession.create()` call.
 *
 * Part of the @seanhogg/ssmjs session layer.
 */

import {
    initWebGPU,
    BPETokenizer,
    HybridMambaModel,
    MambaTrainer,
    diffCheckpoints,
    applyCheckpointDiff,
    type HybridMambaModelConfig,
    type LayerSpec,
    type LayerType,
} from '@seanhogg/builderforce-memory-engine';

import { SessionError } from './errors.js';
import { resolveSessionAsset, type SessionAssetPolicy } from './assets.js';
import type { Tokenizer } from './tokenizer.js';

// ── Opinionated defaults ───────────────────────────────────────────────────────

/** Default tokenizer: Qwen2.5-Coder BPE vocabulary (Apache 2.0). */
const DEFAULT_VOCAB_URL  = 'https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/resolve/main/vocab.json';
const DEFAULT_MERGES_URL = 'https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/resolve/main/merges.txt';

// Checkpoint provenance
// ----------------------
// There is intentionally no hard-coded default checkpoint URL. A model with no
// checkpoint starts from initialised weights and generates poorly until trained
// or adapted — callers must opt in to a checkpoint explicitly via one of:
//   • `checkpointUrl`    — fetch a hosted .bin (browser or any fetch-capable env)
//   • `checkpointBuffer` — load an already-read ArrayBuffer (Node/local files;
//                          fetch() cannot read local paths in Node)
// To produce a checkpoint without a hosted model:
//   • Untrained (deterministic seed): `node tools/generate-bin.js --size nano`
//   • Trained: open tools/pretrain.html, train on a corpus, download the .bin
import { resolveModelConfig } from './presets.js';
import {
    saveToIndexedDB,
    loadFromIndexedDB,
    triggerDownload,
    saveViaFileSystemAPI,
    loadViaFileSystemAPI,
} from './persistence.js';
import { cpuCompletion, type CpuReplay } from './cpuCompletion.js';
import { tokenStream } from './streaming.js';

// ── Public type definitions ────────────────────────────────────────────────────

export interface MambaSessionOptions {
    /** Installed tokenizer and checkpoint assets and the host's live permission to download missing ones. */
    assetPolicy?: SessionAssetPolicy;
    /** URL to a .bin checkpoint file. Optional — model starts with random weights if omitted. */
    checkpointUrl?  : string;
    /**
     * Pre-read checkpoint bytes. Takes precedence over `checkpointUrl` and is
     * loaded directly via `model.loadWeights()` with no network fetch.
     * Use this in Node.js, where `fetch()` cannot read local file paths — read
     * the .bin with `fs` and pass the resulting ArrayBuffer here.
     */
    checkpointBuffer?: ArrayBuffer;
    /** URL to vocab.json. Defaults to the Qwen2.5-Coder vocabulary. */
    vocabUrl?       : string;
    /** URL to merges.txt. Defaults to the Qwen2.5-Coder merge rules. */
    mergesUrl?      : string;
    /** In-memory vocabulary object — alternative to vocabUrl. */
    vocabObject?    : Record<string, number>;
    /** In-memory merges array — alternative to mergesUrl. */
    mergesArray?    : string[];
    /**
     * A fully-constructed tokenizer to use instead of BPETokenizer.
     * When provided, `vocabUrl`, `mergesUrl`, `vocabObject`, and `mergesArray`
     * are all ignored — MambaSession will use this tokenizer directly.
     * The tokenizer must satisfy the `Tokenizer` interface.
     */
    tokenizer?      : Tokenizer;
    /** Unique name for this session, used as the IndexedDB key. Default: 'default'. */
    name?           : string;
    /**
     * Model size preset. Overrides individual model config fields.
     * - 'nano'   : dModel=128,  numLayers=4
     * - 'small'  : dModel=256,  numLayers=6
     * - 'medium' : dModel=512,  numLayers=8  (default)
     * - 'large'  : dModel=768,  numLayers=12
     * - 'custom' : use modelConfig directly
     */
    modelSize?      : 'nano' | 'small' | 'medium' | 'large' | 'custom';
    /** Fine-grained model configuration. Only used when modelSize is 'custom'. */
    modelConfig?    : Partial<HybridMambaModelConfig>;
    /**
     * SSM variant applied to all layers when no layerSchedule is given.
     * Default: 'mamba1' (existing behaviour).
     */
    mambaVersion?   : LayerType extends 'attention' ? never : 'mamba1' | 'mamba2' | 'mamba3';
    /**
     * Per-layer type schedule. Length must equal the resolved numLayers.
     * Overrides mambaVersion when provided.
     *
     * Preset strings:
     *   'jamba' — every 4th layer is attention, rest mamba2
     *   'zamba' — every 6th layer is attention, rest mamba3
     */
    layerSchedule?  : LayerSpec[] | 'jamba' | 'zamba';
    /**
     * Pre-created GPUAdapter to use instead of calling navigator.gpu.requestAdapter().
     * Use this in Node.js environments with @webgpu/node:
     *   import { create as createGPU } from '@webgpu/node';
     *   const gpuAdapter = await createGPU().requestAdapter();
     * When provided, `powerPreference` and `allowCpuFallback` are ignored.
     */
    gpuAdapter?: GPUAdapter;
    /**
     * IDBFactory to use instead of the global `indexedDB`.
     * Use this in Node.js environments with fake-indexeddb:
     *   import { IDBFactory } from 'fake-indexeddb';
     *   const idbFactory = new IDBFactory();
     * When provided, the 'indexedDB' storage target uses this factory.
     */
    idbFactory?: IDBFactory;
    /** WebGPU power preference. Default: 'high-performance'. */
    powerPreference?: 'high-performance' | 'low-power';
    /**
     * When true, MambaSession will attempt to obtain a software (CPU) WebGPU
     * adapter if the preferred GPU adapter is unavailable — for example in
     * environments that lack a discrete GPU or where the browser has disabled
     * WebGPU. Performance will be significantly degraded, but the session will
     * still initialise and produce correct output.
     *
     * Requires a browser/runtime that supports `forceFallbackAdapter: true` on
     * `navigator.gpu.requestAdapter()`. Node.js environments may not have a
     * software adapter available; an error is thrown in that case.
     *
     * Default: false (a missing GPU is a hard error).
     */
    allowCpuFallback?: boolean;
    /** Number of times to retry a failed checkpoint fetch. Default: 2. */
    fetchRetries?   : number;
    /**
     * Deterministic seed for weight initialisation. When set, a model created
     * without a checkpoint initialises reproducibly — the same seed yields
     * byte-identical weights on any machine. Omit for non-reproducible
     * `Math.random` init (the default).
     */
    seed?           : number;
}

export interface CompleteOptions {
    /** Explicit local CPU checkpoint. Never routed to the optional remote bridge. */
    cpuReplay?: CpuReplay;
    maxNewTokens? : number;   // Default: 200
    temperature?  : number;   // Default: 0.8
    topK?         : number;   // Default: 50
    topP?         : number;   // Default: 0.9
}

export interface AdaptOptions {
    epochs?       : number;   // Default: 3
    learningRate? : number;   // Default: 1e-4
    seqLen?       : number;   // Default: 512
    wsla?         : boolean;  // Default: true  (WSLA fast-adapt mode)
    fullTrain?    : boolean;  // Convenience alias: sets wsla=false and epochs=5
    onProgress?   : (epoch: number, loss: number) => void;
    /**
     * Snapshot the weights before adapting and RESTORE them if the adapt produced
     * a non-finite loss or clearly regressed the model's perplexity on the same
     * text. Default true — this is the last line of defence behind WSLA + the
     * per-step trust region that keeps write-through learning from "dying after
     * several executions". Set false to skip the snapshot cost (e.g. bulk full
     * training where you validate externally).
     */
    rollbackOnRegression? : boolean;  // Default: true
    /** Regression tolerance: roll back if post-perplexity > pre × this. Default 1.25. */
    regressionTolerance?  : number;
}

export interface AdaptResult {
    losses     : number[];
    epochCount : number;
    durationMs : number;
    /** True when the adapt was reverted to the pre-adapt snapshot (see below). */
    rolledBack?    : boolean;
    /** Why it rolled back, when it did (`non-finite loss` | `perplexity regression`). */
    rollbackReason?: string;
    /** Perplexity on the adapt text before / after (when measured). */
    perplexityBefore?: number;
    perplexityAfter? : number;
    /** Mean pre-clip gradient L2 norm across the adapt's epochs — the standard
     *  early-warning for an unstable update (it spikes before a loss goes non-finite).
     *  Undefined when the trainer didn't measure it. */
    gradNorm?: number;
}

export type StorageTarget = 'indexedDB' | 'download' | 'fileSystem';

export interface SaveOptions {
    storage?  : StorageTarget;  // Default: 'indexedDB'
    filename? : string;         // Used by 'download' and 'fileSystem'. Default: '<name>.bin'
    key?      : string;         // IndexedDB key override. Default: session name
    /**
     * Base checkpoint to diff against (EVM-6b). When provided, save persists only
     * a sparse DELTA vs this base (online adapt() I/O win) instead of the full
     * model. Reload with `load({ deltaBase })`. Must be an f32 checkpoint of the
     * same config (e.g. a prior `await session.export()` / saved buffer).
     */
    deltaBase?: ArrayBuffer;
}

export interface LoadOptions {
    storage?  : StorageTarget;  // Default: 'indexedDB'
    url?      : string;         // Used when storage is 'url'
    key?      : string;         // IndexedDB key override. Default: session name
    /** Base checkpoint to reconstruct a delta saved with `save({ deltaBase })`. (EVM-6b) */
    deltaBase?: ArrayBuffer;
}

export type CreateStage = 'gpu' | 'tokenizer' | 'model' | 'weights';

export interface CreateProgressEvent {
    stage    : CreateStage;
    progress : number;   // 0.0 – 1.0 within the current stage
    message  : string;
}

export interface SessionInternals {
    device    : GPUDevice;
    model     : HybridMambaModel;
    trainer   : MambaTrainer;
    tokenizer : BPETokenizer;
}

export interface CreateCallbacks {
    onProgress?: (event: CreateProgressEvent) => void;
}

/** Base delay (ms) for the first checkpoint fetch retry. Subsequent retries double this. */
const RETRY_BASE_DELAY_MS  = 500;
/** Multiplier applied to delay on each successive retry. */
const RETRY_BACKOFF_FACTOR = 2;

// ── MambaSession ───────────────────────────────────────────────────────────────

export type GpuMode = 'webgpu' | 'cpu-fallback';

export class MambaSession {
    /** CPU-only entry points, independent of WebGPU initialisation. */
    static readonly cpu: typeof cpuCompletion = cpuCompletion;
    private _device     : GPUDevice;
    private _tokenizer  : BPETokenizer;
    private _model      : HybridMambaModel;
    private _trainer    : MambaTrainer;
    private _name       : string;
    private _destroyed  = false;
    private _gpuMode    : GpuMode = 'webgpu';
    private _idbFactory : IDBFactory | undefined;
    private readonly _assetPolicy: SessionAssetPolicy | undefined;

    /**
     * Whether the session is running on a real GPU ('webgpu') or a software
     * CPU fallback ('cpu-fallback'). Only 'cpu-fallback' when
     * `allowCpuFallback: true` was passed and no GPU was available.
     */
    get gpuMode(): GpuMode { return this._gpuMode; }

    private constructor(
        device      : GPUDevice,
        tokenizer   : BPETokenizer,
        model       : HybridMambaModel,
        trainer     : MambaTrainer,
        name        : string,
        gpuMode     : GpuMode = 'webgpu',
        idbFactory? : IDBFactory,
        assetPolicy?: SessionAssetPolicy,
    ) {
        this._device      = device;
        this._tokenizer   = tokenizer;
        this._model       = model;
        this._trainer     = trainer;
        this._name        = name;
        this._gpuMode     = gpuMode;
        this._idbFactory  = idbFactory;
        this._assetPolicy = assetPolicy;
    }

    // ── Static factory ─────────────────────────────────────────────────────────

    static async create(
        options  : MambaSessionOptions,
        callbacks: CreateCallbacks = {},
    ): Promise<MambaSession> {
        const { onProgress } = callbacks;
        const name        = options.name ?? 'default';
        const fetchRetries = options.fetchRetries ?? 2;

        const emit = (stage: CreateStage, progress: number, message: string) => {
            onProgress?.({ stage, progress, message });
        };

        // Step 1 — GPU
        emit('gpu', 0.0, 'Initialising WebGPU…');
        let device: GPUDevice;
        let gpuMode: GpuMode = 'webgpu';

        if (options.gpuAdapter != null) {
            // Adapter injected externally (e.g. @webgpu/node in Node.js)
            try {
                device = await options.gpuAdapter.requestDevice();
            } catch (err) {
                throw new SessionError(
                    'GPU_UNAVAILABLE',
                    `Failed to acquire GPUDevice from provided gpuAdapter: ${(err as Error).message}`,
                    err,
                );
            }
            emit('gpu', 1.0, 'WebGPU ready (injected adapter)');
        } else {
            try {
                const result = await initWebGPU({
                    powerPreference: options.powerPreference ?? 'high-performance',
                });
                device = result.device;
            } catch (primaryErr) {
                if (!options.allowCpuFallback) {
                    throw new SessionError(
                        'GPU_UNAVAILABLE',
                        `WebGPU initialisation failed: ${(primaryErr as Error).message}. ` +
                        `Set allowCpuFallback: true to attempt a software (CPU) fallback.`,
                        primaryErr,
                    );
                }

                // Attempt software (CPU) adapter — available in Chrome with
                // --enable-unsafe-webgpu or in environments with a WARP/SwiftShader adapter.
                emit('gpu', 0.4,
                    `WebGPU unavailable (${(primaryErr as Error).message}); ` +
                    `attempting CPU software fallback — performance will be degraded.`);

                if (typeof navigator === 'undefined' || !navigator.gpu) {
                    throw new SessionError(
                        'GPU_UNAVAILABLE',
                        'WebGPU is not available in this environment and no software adapter can be requested.',
                        primaryErr,
                    );
                }

                try {
                    const fallbackAdapter = await navigator.gpu.requestAdapter({
                        powerPreference: 'low-power',
                        forceFallbackAdapter: true,
                    });
                    if (!fallbackAdapter) throw new Error('requestAdapter returned null');
                    device   = await fallbackAdapter.requestDevice();
                    gpuMode  = 'cpu-fallback';
                } catch (fallbackErr) {
                    throw new SessionError(
                        'GPU_UNAVAILABLE',
                        `WebGPU unavailable and CPU fallback failed: ${(fallbackErr as Error).message}`,
                        fallbackErr,
                    );
                }
            }
            emit('gpu', 1.0, gpuMode === 'cpu-fallback'
                ? 'CPU software adapter ready (degraded performance)'
                : 'WebGPU ready');
        }

        // Step 2 — Tokenizer
        emit('tokenizer', 0.0, 'Loading tokenizer…');
        let tokenizer: BPETokenizer;
        if (options.tokenizer != null) {
            // Custom tokenizer injected — skip BPETokenizer construction entirely.
            // Wrap it in a BPETokenizer-shaped proxy so the rest of the code is unchanged.
            const custom = options.tokenizer;
            tokenizer = Object.assign(new BPETokenizer(), {
                encode:    (text: string)    => custom.encode(text),
                decode:    (ids: number[])   => custom.decode(ids),
                get vocabSize() { return custom.vocabSize; },
            }) as BPETokenizer;
        } else {
            tokenizer = new BPETokenizer();
            try {
                if (options.vocabObject != null && options.mergesArray != null) {
                    tokenizer.loadFromObjects(options.vocabObject, options.mergesArray);
                } else {
                    const vocabUrl  = options.vocabUrl  ?? DEFAULT_VOCAB_URL;
                    const mergesUrl = options.mergesUrl ?? DEFAULT_MERGES_URL;
                    const vocab = await resolveSessionAsset('tokenizer-vocab', vocabUrl, options.assetPolicy);
                    const vocabObject = await vocab.json() as Record<string, number>;
                    const merges = await resolveSessionAsset('tokenizer-merges', mergesUrl, options.assetPolicy);
                    const mergeLines = (await merges.text()).split('\n').filter((line) => line && !line.startsWith('#'));
                    await tokenizer.load(vocabObject, mergeLines);
                }
            } catch (err) {
                if (err instanceof SessionError && err.code === 'ASSET_UNAVAILABLE_OFFLINE') throw err;
                throw new SessionError(
                    'TOKENIZER_LOAD_FAILED',
                    `Tokenizer failed to load: ${(err as Error).message}`,
                    err,
                );
            }
        }
        emit('tokenizer', 1.0, 'Tokenizer ready');

        // Step 3 — Model & Trainer
        emit('model', 0.0, 'Building model…');
        const vocabSize = tokenizer.vocabSize > 0 ? tokenizer.vocabSize : 1;
        const config    = resolveModelConfig(options, vocabSize);
        const model     = new HybridMambaModel(device, config);
        const trainer   = new MambaTrainer(model, tokenizer);
        emit('model', 1.0, 'Model ready');

        // Step 4 — Checkpoint (optional)
        // A pre-read buffer takes precedence over a URL (Node/local-file path);
        // fetch() is only used when a URL is supplied.
        if (options.checkpointBuffer != null) {
            emit('weights', 0.0, 'Loading checkpoint…');
            try {
                await model.loadWeights(options.checkpointBuffer);
            } catch (err) {
                throw new SessionError(
                    'CHECKPOINT_INVALID',
                    `Checkpoint buffer is invalid or incompatible: ${(err as Error).message}`,
                    err,
                );
            }
            emit('weights', 1.0, 'Checkpoint loaded');
        } else if (options.checkpointUrl != null) {
            emit('weights', 0.0, 'Fetching checkpoint…');
            let buffer: ArrayBuffer | null = null;
            let lastErr: unknown;

            for (let attempt = 0; attempt <= fetchRetries; attempt++) {
                try {
                    const res = await resolveSessionAsset('checkpoint', options.checkpointUrl, options.assetPolicy);
                    buffer = await res.arrayBuffer();
                    break;
                } catch (err) {
                    if (err instanceof SessionError && err.code === 'ASSET_UNAVAILABLE_OFFLINE') throw err;
                    lastErr = err;
                    if (attempt < fetchRetries) {
                        await sleep(RETRY_BASE_DELAY_MS * Math.pow(RETRY_BACKOFF_FACTOR, attempt));
                    }
                }
            }

            if (buffer == null) {
                throw new SessionError(
                    'CHECKPOINT_FETCH_FAILED',
                    `Failed to fetch checkpoint from "${options.checkpointUrl}" after ${fetchRetries + 1} attempt(s): ${(lastErr as Error).message}`,
                    lastErr,
                );
            }

            try {
                await model.loadWeights(buffer);
            } catch (err) {
                throw new SessionError(
                    'CHECKPOINT_INVALID',
                    `Checkpoint file is invalid or incompatible: ${(err as Error).message}`,
                    err,
                );
            }
            emit('weights', 1.0, 'Checkpoint loaded');
        }

        return new MambaSession(device, tokenizer, model, trainer, name, gpuMode, options.idbFactory, options.assetPolicy);
    }

    // ── Text generation ────────────────────────────────────────────────────────

    async complete(prompt: string, options: CompleteOptions = {}): Promise<string> {
        this._assertNotDestroyed();
        if (options.cpuReplay !== undefined) return cpuCompletion.complete(prompt, { ...options, cpuReplay: options.cpuReplay });

        const {
            maxNewTokens = 200,
            temperature  = 0.8,
            topK         = 50,
            topP         = 0.9,
        } = options;

        const promptIds = this._tokenizer.encode(prompt);
        const outputIds = await this._model.generate(promptIds, maxNewTokens, {
            temperature,
            topK,
            topP,
        });

        // Return the continuation only (not the original prompt tokens)
        const continuationIds = outputIds.slice(promptIds.length);
        return this._tokenizer.decode(continuationIds);
    }

    async *completeStream(
        prompt : string,
        options: CompleteOptions = {},
    ): AsyncIterable<string> {
        this._assertNotDestroyed();
        if (options.cpuReplay !== undefined) {
            yield* cpuCompletion.completeStream(prompt, { ...options, cpuReplay: options.cpuReplay });
            return;
        }

        const {
            maxNewTokens = 200,
            temperature  = 0.8,
            topK         = 50,
            topP         = 0.9,
        } = options;

        const promptIds = this._tokenizer.encode(prompt);

        for await (const tokenId of tokenStream(this._model, promptIds, maxNewTokens, {
            temperature,
            topK,
            topP,
        })) {
            yield this._tokenizer.decode([tokenId]);
        }
    }

    // ── Embedding ──────────────────────────────────────────────────────────────

    /**
     * Returns a fixed-length (`dModel`) L2-normalised embedding for `text`,
     * derived from the model's final hidden state. Suitable for cosine-similarity
     * semantic search (see MemoryStore.recallSimilar).
     *
     * Returns a zero vector for empty input.
     */
    async embed(text: string): Promise<Float32Array> {
        this._assertNotDestroyed();
        const ids = this._tokenizer.encode(text);
        if (ids.length === 0) {
            return new Float32Array(this._model.config.dModel);
        }
        return this._model.embed(ids);
    }

    // ── Fine-tuning ────────────────────────────────────────────────────────────

    async adapt(text: string, options: AdaptOptions = {}): Promise<AdaptResult> {
        this._assertNotDestroyed();

        let {
            epochs       = 3,
            wsla         = true,
        } = options;
        const {
            learningRate = 1e-4,
            seqLen       = 512,
            fullTrain    = false,
            onProgress,
        } = options;

        // Convenience alias: fullTrain overrides wsla and epoch defaults
        if (fullTrain) {
            wsla   = false;
            epochs = options.epochs ?? 5;
        }

        const encoded = this._tokenizer.encode(text);
        if (encoded.length < 2) {
            throw new SessionError(
                'INPUT_TOO_SHORT',
                'The input text encodes to fewer than 2 tokens and cannot be used for training.',
            );
        }

        const rollbackOnRegression = options.rollbackOnRegression ?? true;
        const regressionTolerance  = options.regressionTolerance ?? 1.25;

        // Snapshot the weights and measure the pre-adapt perplexity so a bad adapt
        // can be reverted. This is what makes repeated write-through learning safe:
        // an update that produces NaN/Inf or clearly worsens the model is undone
        // instead of persisting and compounding across executions.
        let snapshot: ArrayBuffer | null = null;
        let perplexityBefore: number | undefined;
        if (rollbackOnRegression) {
            snapshot = await this._model.exportWeights();
            perplexityBefore = await this._trainer.evaluate(text).catch(() => undefined);
        }

        const startTime = Date.now();
        // Capture the per-epoch grad norm (instability signal) without disturbing the
        // caller's own progress callback.
        const gradNorms: number[] = [];
        const losses    = await this._trainer.train(text, {
            epochs,
            learningRate,
            seqLen,
            wsla,
            trackGradNorm: true,
            onEpochEnd: (epoch, loss, gradNorm) => {
                if (typeof gradNorm === 'number' && Number.isFinite(gradNorm)) gradNorms.push(gradNorm);
                onProgress?.(epoch, loss);
            },
        });
        const gradNorm = gradNorms.length
            ? gradNorms.reduce((a, b) => a + b, 0) / gradNorms.length
            : undefined;

        const base: AdaptResult = {
            losses,
            epochCount : losses.length,
            durationMs : Date.now() - startTime,
            gradNorm,
        };

        if (!rollbackOnRegression || !snapshot) return base;

        // Validate the adapt. Roll back on a non-finite loss (the update poisoned
        // the weights) or a perplexity regression beyond tolerance.
        const nonFiniteLoss = losses.some((l) => !Number.isFinite(l));
        const perplexityAfter = await this._trainer.evaluate(text).catch(() => Number.POSITIVE_INFINITY);
        const regressed =
            Number.isFinite(perplexityBefore ?? NaN) && Number.isFinite(perplexityAfter) &&
            perplexityAfter > (perplexityBefore as number) * regressionTolerance;

        if (nonFiniteLoss || !Number.isFinite(perplexityAfter) || regressed) {
            await this._model.loadWeights(snapshot);
            return {
                ...base,
                rolledBack    : true,
                rollbackReason: nonFiniteLoss || !Number.isFinite(perplexityAfter) ? 'non-finite loss' : 'perplexity regression',
                perplexityBefore,
                perplexityAfter,
            };
        }

        return { ...base, rolledBack: false, perplexityBefore, perplexityAfter };
    }

    // ── Evaluation ─────────────────────────────────────────────────────────────

    async evaluate(text: string): Promise<number> {
        this._assertNotDestroyed();
        return this._trainer.evaluate(text);
    }

    // ── Persistence ────────────────────────────────────────────────────────────

    async save(options: SaveOptions = {}): Promise<void> {
        this._assertNotDestroyed();

        const storage  = options.storage  ?? 'indexedDB';
        const key      = options.key      ?? this._name;
        const filename = options.filename ?? `${this._name}.bin`;

        // EVM-6b: when a base is supplied, persist only the sparse delta vs it
        // (f32 both sides) — an online adapt() then writes kilobytes, not the
        // whole model. Otherwise write the full checkpoint as before.
        const buffer = options.deltaBase
            ? diffCheckpoints(options.deltaBase, await this._model.exportWeights({ fp16: false }))
            : await this._model.exportWeights();

        switch (storage) {
            case 'indexedDB':
                await saveToIndexedDB(key, buffer, this._idbFactory);
                break;
            case 'download':
                await triggerDownload(filename, buffer);
                break;
            case 'fileSystem':
                await saveViaFileSystemAPI(filename, buffer);
                break;
            default:
                throw new SessionError('STORAGE_UNAVAILABLE', `Unknown storage target: "${storage as string}"`);
        }
    }

    async load(options: LoadOptions = {}): Promise<boolean> {
        this._assertNotDestroyed();

        const storage = options.storage ?? 'indexedDB';
        const key     = options.key     ?? this._name;

        let buffer: ArrayBuffer | undefined;

        switch (storage) {
            case 'indexedDB': {
                buffer = await loadFromIndexedDB(key, this._idbFactory);
                break;
            }
            case 'fileSystem': {
                buffer = await loadViaFileSystemAPI();
                break;
            }
            default: {
                // Treat any other string as a URL fetch (covers custom `url` option)
                const url = options.url;
                if (!url) {
                    throw new SessionError(
                        'STORAGE_UNAVAILABLE',
                        'load() with storage other than "indexedDB" or "fileSystem" requires a url option.',
                    );
                }
                const res = await resolveSessionAsset('checkpoint', url, this._assetPolicy);
                buffer = await res.arrayBuffer();
            }
        }

        if (buffer == null) return false;

        // EVM-6b: a delta saved with `save({ deltaBase })` is reconstructed against
        // the same base before loading.
        if (options.deltaBase) {
            buffer = applyCheckpointDiff(options.deltaBase, buffer);
        }

        try {
            await this._model.loadWeights(buffer);
        } catch (err) {
            throw new SessionError(
                'CHECKPOINT_INVALID',
                `Saved checkpoint is invalid or incompatible: ${(err as Error).message}`,
                err,
            );
        }

        return true;
    }

    // ── Resource cleanup ───────────────────────────────────────────────────────

    destroy(): void {
        if (this._destroyed) return;
        this._destroyed = true;
        this._device.destroy();
    }

    // ── Escape hatch ───────────────────────────────────────────────────────────

    get internals(): SessionInternals {
        return {
            device    : this._device,
            model     : this._model,
            trainer   : this._trainer,
            tokenizer : this._tokenizer,
        };
    }

    // ── Private helpers ────────────────────────────────────────────────────────

    private _assertNotDestroyed(): void {
        if (this._destroyed) {
            throw new SessionError(
                'SESSION_DESTROYED',
                'This MambaSession has been destroyed. Create a new session with MambaSession.create().',
            );
        }
    }
}

function sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
}
