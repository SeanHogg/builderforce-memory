/**
 * tests/device_webgpu.test.ts — the adapter probe and the capped device request.
 * The three probe cases are moved from brain-embedded `webgpu.test.ts` with their
 * assertions unchanged except that the page-engine failure report (a brain-embedded
 * policy, asserted there) is replaced by the probe's own `error` field; runner: Jest, and
 * the 5 s bound is injected as a short `timeoutMs` instead of fake timers.
 */

import { WEBGPU_ADAPTER_TIMEOUT_MS, cappedLimits, probeWebGpuAdapter, requestWebGpuDevice } from '../src/device/index';

describe('probeWebGpuAdapter', () => {
  test('reads a hung adapter request as no WebGPU after the bound, with the reason reported', async () => {
    const hung = { requestAdapter: () => new Promise<never>(() => undefined) };
    const probe = await probeWebGpuAdapter({ gpu: hung, timeoutMs: 20 });
    expect(probe).toMatchObject({ supported: false, reason: 'adapter_timeout' });
    expect((probe.error as Error).message).toContain('did not settle');
    expect(WEBGPU_ADAPTER_TIMEOUT_MS).toBe(5_000);
  });

  test('reads an adapter that answers in time', async () => {
    const gpu = {
      requestAdapter: async () => ({ features: { has: (name: string) => name === 'shader-f16' }, limits: { maxBufferSize: 64, maxStorageBufferBindingSize: 32 } }),
    };
    await expect(probeWebGpuAdapter({ gpu })).resolves.toMatchObject({ supported: true, f16: true, maxBufferSizeBytes: 64, maxStorageBufferBindingSizeBytes: 32 });
  });

  test('no adapter and no WebGPU read as unsupported', async () => {
    await expect(probeWebGpuAdapter({ gpu: { requestAdapter: async () => null } })).resolves.toMatchObject({ supported: false, reason: 'no_adapter' });
    await expect(probeWebGpuAdapter({ gpu: undefined, env: {} })).resolves.toMatchObject({ supported: false, reason: 'webgpu_missing' });
    await expect(probeWebGpuAdapter({ gpu: null })).resolves.toMatchObject({ supported: false, reason: 'webgpu_missing' });
  });

  test('a rejected request carries its message as the reason and its error', async () => {
    const boom = new Error('gpu process gone');
    const probe = await probeWebGpuAdapter({ gpu: { requestAdapter: async () => { throw boom; } } });
    expect(probe).toMatchObject({ supported: false, reason: 'gpu process gone', error: boom });
  });

  test('lists features, adapter info and the requested power preference; reads env.navigator.gpu', async () => {
    let asked: unknown;
    const features = new Set(['shader-f16', 'timestamp-query']);
    const env = {
      navigator: {
        gpu: {
          requestAdapter: async (o: unknown) => {
            asked = o;
            return { features, limits: { maxComputeInvocationsPerWorkgroup: 256 }, info: { vendor: 'nv', architecture: 'ada', device: '4090' } };
          },
        },
      },
    };
    const probe = await probeWebGpuAdapter({ env, powerPreference: 'low-power' });
    expect(asked).toEqual({ powerPreference: 'low-power' });
    expect(probe).toMatchObject({ supported: true, f16: true, label: 'nv ada 4090', maxComputeInvocationsPerWorkgroup: 256, powerPreference: 'low-power' });
    expect(probe.features).toEqual(['shader-f16', 'timestamp-query']);
  });
});

describe('cappedLimits / requestWebGpuDevice', () => {
  const adapter = (limits: Record<string, number>, onDevice?: (d: unknown) => void) => ({
    limits,
    requestDevice: async (d: unknown) => { onDevice?.(d); return { device: true }; },
  });

  test('each cap is clamped to the adapter limit', () => {
    const a = adapter({ maxBufferSize: 100, maxStorageBufferBindingSize: 900, maxComputeInvocationsPerWorkgroup: 128 });
    expect(cappedLimits(a, { maxBufferSize: 500, maxStorageBufferBindingSize: 500, maxComputeInvocationsPerWorkgroup: 256 }))
      .toEqual({ maxBufferSize: 100, maxStorageBufferBindingSize: 500, maxComputeInvocationsPerWorkgroup: 128 });
  });

  test('only the limits asked for are requested', () => {
    expect(cappedLimits(adapter({ maxBufferSize: 10 }), { maxBufferSize: 5 })).toEqual({ maxBufferSize: 5 });
  });

  test('requestWebGpuDevice passes the capped limits and propagates rejection', async () => {
    let got: unknown;
    await requestWebGpuDevice(adapter({ maxBufferSize: 10 }, (d) => { got = d; }), { maxBufferSize: 99 });
    expect(got).toEqual({ requiredLimits: { maxBufferSize: 10 } });
    await expect(requestWebGpuDevice({ limits: {} }, {})).rejects.toThrow('cannot request a device');
  });
});
