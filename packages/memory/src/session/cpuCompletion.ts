import type { CompleteOptions } from './session.js';
import type { Tokenizer } from './tokenizer.js';
import { cooperativeBudget, yieldToEventLoop } from '../knowledge/cooperative.js';
import { sampleToken } from './streaming.js';

/** The host verifies the model and tokenizer assets before supplying these handles. */
export interface CpuReplay {
    // A structural port keeps both runtime and type imports compatible with older engines.
    checkpoint: {
        readonly identity?: { readonly tokenizerRevision: string; readonly eosId: number };
        readonly maxPositions: number;
        readonly vocabSize: number;
        open(scope: CpuReplay['scope']): {
            advance(scope: CpuReplay['scope'], ids: number[]): Float32Array;
            reset(scope: CpuReplay['scope']): void;
        };
    };
    scope: { tenant: string; project: string; stream: string; modelRevision: string };
    tokenizer: Tokenizer & {
        readonly revision: string;
        createDecoder?(): { push(id: number): string; finish(): string };
    };
    signal?: AbortSignal;
}

type Options = CompleteOptions & { cpuReplay: CpuReplay };

function checkedBinding({ checkpoint, tokenizer }: CpuReplay) {
    const { identity, maxPositions, vocabSize } = checkpoint;
    if (!identity || !identity.tokenizerRevision || identity.tokenizerRevision !== tokenizer.revision
        || vocabSize !== tokenizer.vocabSize || !Number.isSafeInteger(maxPositions) || maxPositions < 1) {
        throw new Error('CPU checkpoint requires its matching tokenizer');
    }
    return { eosId: identity.eosId, maxPositions, vocabSize };
}

function checkedSampling({ maxNewTokens = 200, temperature = 0.8, topK = 50, topP = 0.9 }: Options) {
    if (!Number.isSafeInteger(maxNewTokens) || maxNewTokens < 0 || !Number.isSafeInteger(topK) || topK < 1
        || !Number.isFinite(temperature) || temperature < 0 || !Number.isFinite(topP) || topP <= 0 || topP > 1) {
        throw new RangeError('Invalid CPU generation options');
    }
    return { maxNewTokens, temperature, topK, topP };
}

async function prefill(
    ids: number[], maxPositions: number, advance: (ids: number[]) => Float32Array, signal?: AbortSignal,
): Promise<Float32Array> {
    if (!ids.length) throw new RangeError('CPU replay needs a nonempty tokenized prompt');
    let logits: Float32Array = new Float32Array(0);
    for (let i = 0; i < ids.length; i += maxPositions) {
        if (i && signal) await yieldToEventLoop();
        signal?.throwIfAborted();
        logits = advance(ids.slice(i, i + maxPositions));
    }
    return logits;
}

/** Each completion owns one independent state. Never replay earlier IDs during decode. */
async function* cpuTokens(prompt: string, options: Options): AsyncGenerator<number> {
    const { cpuReplay } = options;
    const { checkpoint, tokenizer, signal } = cpuReplay;
    const { eosId, maxPositions, vocabSize } = checkedBinding(cpuReplay);
    const { maxNewTokens, ...sampling } = checkedSampling(options);
    const scope = { ...cpuReplay.scope };
    signal?.throwIfAborted();
    const session = checkpoint.open(scope);
    try {
        if (!maxNewTokens) return;
        const advance = (ids: number[]) => session.advance(scope, ids);
        let logits = await prefill(tokenizer.encode(prompt), maxPositions, advance, signal);
        const budget = signal && cooperativeBudget();
        for (let i = 0; i < maxNewTokens; i++) {
            signal?.throwIfAborted();
            const id = sampleToken(logits.subarray(-vocabSize), sampling);
            yield id;
            if (id === eosId || i + 1 === maxNewTokens) return;
            if (budget && (budget.due() || (i + 1) % 8 === 0)) await budget.pause();
            signal?.throwIfAborted();
            logits = advance([id]);
        }
    } finally {
        session.reset(scope);
    }
}

/** Also available directly without a GPU, a network connection, or a model registry. */
export const cpuCompletion = Object.freeze({
    async complete(prompt: string, options: Options): Promise<string> {
        const { tokenizer } = options.cpuReplay;
        const output: number[] = [];
        for await (const id of cpuTokens(prompt, options)) output.push(id);
        return tokenizer.decode(output);
    },
    async *completeStream(prompt: string, options: Options): AsyncGenerator<string> {
        const { tokenizer } = options.cpuReplay;
        const decoder = tokenizer.createDecoder?.();
        if (!decoder) {
            // Token boundaries can split a UTF-8 sequence. A generic tokenizer can only
            // promise to decode a complete sequence, so emit one complete response.
            const text = await cpuCompletion.complete(prompt, options);
            if (text) yield text;
            return;
        }
        for await (const id of cpuTokens(prompt, options)) {
            const part = decoder.push(id);
            if (part) yield part;
        }
        const tail = decoder.finish();
        if (tail) yield tail;
    },
});
