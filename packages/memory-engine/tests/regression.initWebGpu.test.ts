/**
 * tests/regression.initWebGpu.test.ts — `initWebGPU` now asks the `./device` adapter probe
 * for its adapter and requests its device through the shared capped-limits helper. Its
 * public behaviour (signature, error messages, requested limits, result shape) holds.
 */

import { initWebGPU } from '../src/utils/gpu_utils';

const g = globalThis as unknown as { navigator?: unknown };
const original = Object.getOwnPropertyDescriptor(globalThis, 'navigator');

function setNavigator(value: unknown): void {
  Object.defineProperty(globalThis, 'navigator', { value, configurable: true, writable: true });
}

afterEach(() => {
  if (original) Object.defineProperty(globalThis, 'navigator', original);
  else delete g.navigator;
});

const GB3 = 3 * 1024 * 1024 * 1024;

describe('regression: initWebGPU keeps its behaviour on the shared device probe', () => {
  test('regression: no navigator.gpu throws the unchanged "not available" message', async () => {
    setNavigator({});
    await expect(initWebGPU()).rejects.toThrow('WebGPU is not available in this environment.');
  });

  test('regression: a null adapter throws the unchanged "Failed to acquire" message', async () => {
    setNavigator({ gpu: { requestAdapter: async () => null } });
    await expect(initWebGPU()).rejects.toThrow('Failed to acquire a GPUAdapter.');
  });

  test('regression: a rejected requestAdapter propagates the original error', async () => {
    const boom = new Error('adapter exploded');
    setNavigator({ gpu: { requestAdapter: async () => { throw boom; } } });
    await expect(initWebGPU()).rejects.toBe(boom);
  });

  test('regression: requests the preferred adapter and a device capped at 3 GB / 256 invocations', async () => {
    let adapterOpts: unknown;
    let deviceDesc: unknown;
    const device = { lost: new Promise(() => undefined) };
    const adapter = {
      limits: { maxBufferSize: 10 * GB3, maxStorageBufferBindingSize: 1024, maxComputeInvocationsPerWorkgroup: 1024 },
      requestDevice: async (d: unknown) => { deviceDesc = d; return device; },
    };
    setNavigator({ gpu: { requestAdapter: async (o: unknown) => { adapterOpts = o; return adapter; } } });

    const result = await initWebGPU({ powerPreference: 'low-power' });

    expect(adapterOpts).toEqual({ powerPreference: 'low-power' });
    expect(deviceDesc).toEqual({
      requiredLimits: { maxBufferSize: GB3, maxStorageBufferBindingSize: 1024, maxComputeInvocationsPerWorkgroup: 256 },
    });
    expect(result.device).toBe(device);
    expect(result.adapter).toBe(adapter);
  });

  test('regression: defaults to the high-performance adapter and logs a lost device', async () => {
    let adapterOpts: unknown;
    const lost = Promise.resolve({ reason: 'unknown', message: 'driver reset' });
    const adapter = {
      limits: { maxBufferSize: 1, maxStorageBufferBindingSize: 1, maxComputeInvocationsPerWorkgroup: 1 },
      requestDevice: async () => ({ lost }),
    };
    setNavigator({ gpu: { requestAdapter: async (o: unknown) => { adapterOpts = o; return adapter; } } });
    const errors: unknown[][] = [];
    const spy = console.error;
    console.error = (...a: unknown[]) => { errors.push(a); };
    try {
      await initWebGPU();
      await new Promise((r) => setTimeout(r, 0));
    } finally {
      console.error = spy;
    }
    expect(adapterOpts).toEqual({ powerPreference: 'high-performance' });
    expect(errors).toEqual([['WebGPU device lost:', 'driver reset']]);
  });
});
