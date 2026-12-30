/** Opt-in, in-process replay of a trained CPU Mamba-1 checkpoint. */
import { cpuWeightsFromNamed, forwardCpuChunk, namedWeights, type CpuModelDims, type CpuModelWeights } from './model_cpu.js';
import type { Mamba1Carry } from './cpu_carry.js';

/** Upper bound on transient work, counting all lanes in this call. */
export const MAX_MAMBA1_CHUNK_POSITIONS = 64;

export interface Mamba1Scope {
    readonly tenant: string;
    readonly project: string;
    readonly stream: string;
    readonly modelRevision: string;
}

export interface Mamba1Session {
    /** Positions processed per lane since reset. */
    readonly length: number;
    /** Bytes retained in state buffers, excluding checkpoint weights and temporary activations. */
    readonly stateBytes: number;
    /** Batch-major token IDs, followed in the same lane order every call. Returns batch-major logits. */
    advance(scope: Mamba1Scope, tokens: ArrayLike<number>): Float32Array;
    reset(scope: Mamba1Scope): void;
}

const scopeKeys = ['tenant', 'project', 'stream', 'modelRevision'] as const;

/**
 * Snapshot caller-supplied weights ONCE and share only these immutable weights across sessions.
 * The host authenticates each scope and verifies the checkpoint provenance and tokenizer before
 * opening a session. No discovery, seeding, training, persistence or writes to canonical facts.
 */
export function createMamba1Checkpoint(revision: string, dimensions: CpuModelDims, trained: CpuModelWeights) {
    if (typeof revision !== 'string' || !revision.trim()) throw new Error('Expected a checkpoint revision');
    const dims = { ...dimensions };
    for (const key of ['vocabSize', 'dModel', 'dState', 'dConv', 'dInner', 'dtRank', 'numLayers'] as const) {
        if (!Number.isSafeInteger(dims[key]) || dims[key] < 1) throw new RangeError(`Invalid model dimension ${key}`);
    }
    if (trained.layers.length !== dims.numLayers) throw new RangeError('Checkpoint layer count mismatch');
    const tensors = namedWeights(trained);
    for (const [key, tensor] of tensors) {
        if (!(tensor instanceof Float32Array) || !tensor.every(Number.isFinite)) throw new Error(`Invalid checkpoint tensor ${key}`);
        tensors.set(key, tensor.slice());
    }
    const weights = cpuWeightsFromNamed(tensors, dims);

    return {
        open(scope: Mamba1Scope, batch = 1): Mamba1Session {
            if (!Number.isSafeInteger(batch) || batch < 1 || batch > MAX_MAMBA1_CHUNK_POSITIONS) {
                throw new RangeError('Invalid batch size');
            }
            const owner = { ...scope };
            if (owner.modelRevision !== revision || scopeKeys.some(key => typeof owner[key] !== 'string' || !owner[key].trim())) {
                throw new Error('Invalid memory scope or model revision');
            }
            const check = (requested: Mamba1Scope) => {
                if (scopeKeys.some(key => requested[key] !== owner[key])) throw new Error('Memory scope mismatch');
            };

            let layers: Mamba1Carry[] = [];
            let length = 0;
            return {
                get length() { return length; },
                get stateBytes() { return layers.reduce((n, layer) => n + layer.conv.byteLength + layer.scan.byteLength, 0); },
                advance(requested, tokens) {
                    check(requested);
                    const size = tokens.length;
                    if (!Number.isSafeInteger(size) || size < 1 || size > MAX_MAMBA1_CHUNK_POSITIONS || size % batch !== 0) {
                        throw new RangeError('Expected a nonempty, rectangular bounded token chunk');
                    }
                    const ids = new Uint32Array(size);
                    for (let i = 0; i < size; i++) {
                        const id = tokens[i]!;
                        if (!Number.isInteger(id) || id < 0 || id >= dims.vocabSize) throw new RangeError('Invalid token id');
                        ids[i] = id;
                    }
                    // A rejected chunk must not advance any lane. Each layer replaces its own
                    // carry with new arrays, so a shallow copy isolates the entire candidate.
                    const staged = layers.slice();
                    const logits = forwardCpuChunk(ids, weights, dims, batch, staged);
                    if (!logits.every(Number.isFinite) || staged.some(l => !l.conv.every(Number.isFinite) || !l.scan.every(Number.isFinite))) {
                        throw new Error('Non-finite Mamba-1 output');
                    }
                    layers = staged;
                    length += size / batch;
                    return logits;
                },
                reset(requested) {
                    check(requested);
                    layers = [];
                    length = 0;
                },
            };
        },
    };
}
