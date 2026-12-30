import { yieldToEventLoop } from '../src/knowledge/cooperative.js';
import { jest } from '@jest/globals';
import { createMamba1Checkpoint, cpuModelBackward, zeroCpuModelGrads } from '@seanhogg/builderforce-memory-engine';
import { MambaSession } from '../src/session/session.js';
import { SSMRuntime } from '../src/runtime/SSMRuntime.js';
import type { CpuReplay } from '../src/session/cpuCompletion.js';

const scope = { tenant: 'org', project: 'index', stream: 'thread', modelRevision: 'step-1' };
const dims = { vocabSize: 3, dModel: 2, dState: 1, dInner: 4, dtRank: 1, dConv: 2, numLayers: 1 };
const identity = { tenant: scope.tenant, project: scope.project, tokenizerRevision: 'letters', eosId: 2 };
const tokenizer = {
    revision: identity.tokenizerRevision, vocabSize: dims.vocabSize,
    encode: (s: string) => Array.from(s, ch => 'abc'.indexOf(ch)),
    createDecoder: () => ({ push: (id: number) => 'abc'[id]!, finish: () => '' }),
    decode: (ids: number[]) => ids.map(id => 'abc'[id]).join(''),
};

// One SGD update on a tiny alphabet makes token b the most likely continuation.
const weights = zeroCpuModelGrads(dims);
const { grads } = cpuModelBackward([0], [1], weights, dims, 1, 1);
weights.lmHeadBias.set(grads.get('lm_head_bias')!.map(x => -0.1 * x));
const checkpoint = createMamba1Checkpoint(scope.modelRevision, dims, weights, identity);
const cpuReplay = { checkpoint, scope, tokenizer };
const opts = { cpuReplay, maxNewTokens: 4, topK: 1 };

async function collect(stream: AsyncIterable<string>) {
    let text = '';
    for await (const part of stream) text += part;
    return text;
}

test('regression: CPU-only completion and streaming process the prompt once and discard the carry', async () => {
    const reset = jest.fn();
    const chunks: number[] = [];
    const port: CpuReplay['checkpoint'] = {
        ...checkpoint,
        open(owner) {
            const session = checkpoint.open(owner);
            return {
                advance(s, ids) { chunks.push(ids.length); return session.advance(s, ids); },
                reset(s) { session.reset(s); reset(); },
            };
        },
    };
    const options = { ...opts, cpuReplay: { ...cpuReplay, checkpoint: port } };
    const prompt = 'a'.repeat(67);
    expect(await MambaSession.cpu.complete(prompt, options)).toBe('bbbb');
    expect(chunks).toEqual([64, 3, 1, 1, 1]);
    expect(await collect(MambaSession.cpu.completeStream(prompt, options))).toBe('bbbb');
    expect(reset).toHaveBeenCalledTimes(2);

    const stream = MambaSession.cpu.completeStream(prompt, options);
    await stream.next();
    await stream.return(undefined);
    expect(reset).toHaveBeenCalledTimes(3);
    const controller = new AbortController();
    const aborted = MambaSession.cpu.completeStream(prompt, { ...opts, cpuReplay: { ...options.cpuReplay, signal: controller.signal } });
    await aborted.next();
    controller.abort();
    await expect(aborted.next()).rejects.toThrow();
    await expect(MambaSession.cpu.complete('?', options)).rejects.toThrow(/token/);
    expect(reset).toHaveBeenCalledTimes(5);
    expect(await MambaSession.cpu.complete('abc', options)).toBe('bbbb');
});

test('regression: only the bound tokenizer, project, tenant and model revision can complete', async () => {
    const withoutIdentity = createMamba1Checkpoint(scope.modelRevision, dims, weights);
    for (const failure of [
        { tokenizer: { ...tokenizer, revision: 'other' } },
        { tokenizer: { ...tokenizer, vocabSize: 7 } },
        { checkpoint: withoutIdentity },
        { scope: { ...scope, modelRevision: 'step-2' } },
        { scope: { ...scope, project: 'other' } },
        { scope: { ...scope, tenant: 'other' } },
        { scope: { ...scope, stream: '' } },
    ]) {
        await expect(MambaSession.cpu.complete('a', { ...opts, cpuReplay: { ...cpuReplay, ...failure } })).rejects.toThrow();
    }
    const eos = createMamba1Checkpoint(scope.modelRevision, dims, weights, { ...identity, eosId: 1 });
    expect(await MambaSession.cpu.complete('a', { ...opts, cpuReplay: { ...cpuReplay, checkpoint: eos } })).toBe('b');
});

test('regression: explicit CPU generation never routes to the transformer, even after a bad binding', async () => {
    // Skip GPU construction only. Exercise the real instance methods with no GPU or fallback model.
    const create = jest.spyOn(MambaSession, 'create').mockResolvedValue(Object.create(MambaSession.prototype));
    try {
        const bridge = { supportsStreaming: false, generate: jest.fn(async () => 'external') };
        const runtime = await SSMRuntime.create({ session: {}, routingStrategy: 'transformer', bridge });
        const encode = jest.fn(tokenizer.encode);
        const options = { ...opts, system: 'a', cpuReplay: { ...cpuReplay, tokenizer: { ...tokenizer, encode } } };
        expect(await runtime.generate('a', opts)).toBe('bbbb');
        expect(await collect(runtime.streamHybrid('a', opts))).toBe('bbbb');
        await expect(runtime.generate('a', options)).rejects.toThrow(/token/);
        expect(encode).toHaveBeenCalledWith('a\na');
        expect(bridge.generate).not.toHaveBeenCalled();
        expect(await runtime.generate('a')).toBe('external');
    } finally {
        create.mockRestore();
    }
});

test('regression: buffered decoding joins split tokens when a tokenizer has no incremental decoder', async () => {
    const codec = {
        revision: tokenizer.revision, vocabSize: dims.vocabSize, encode: tokenizer.encode,
        decode: (ids: number[]) => ids.length === 4 ? '💬' : '�',
    };
    const options = { ...opts, cpuReplay: { ...cpuReplay, tokenizer: codec } };
    const { completeStream } = MambaSession.cpu;
    expect(await collect(completeStream('a', options))).toBe('💬');
    expect(await MambaSession.cpu.complete('a', options)).toBe('💬');
});

test.each([1, 140])('regression: a host event cancels CPU work during decode or prompt processing (%i IDs)', async length => {
    const controller = new AbortController();
    const cancel = yieldToEventLoop().then(() => controller.abort());
    const options = { ...opts, maxNewTokens: 64, cpuReplay: { ...cpuReplay, signal: controller.signal } };
    await expect(MambaSession.cpu.complete('a'.repeat(length), options)).rejects.toThrow();
    await cancel;
    expect(await MambaSession.cpu.complete('abc', opts)).toBe('bbbb');
});
