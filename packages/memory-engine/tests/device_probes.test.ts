/**
 * tests/device_probes.test.ts — the `./device` subpath's synchronous probes, each driven
 * through an injected env. The capability-report cases are moved unchanged from
 * builderforce-webcontainers `inference-capabilities.test.ts` (runner adapted: Jest).
 */

import {
  DEFAULT_RAM_BYTES,
  detectBackendEnv,
  detectCrossOriginIsolated,
  detectSharedArrayBuffer,
  detectWasm,
  detectWasmSimd,
  hasWebGpu,
  hasWebNn,
  probeDeviceMemoryBytes,
  probeHardwareConcurrency,
  probeRamBytes,
  probeRuntimeCapabilities,
  probeStorageQuotaBytes,
  probeWebNn,
  watchDeviceLoss,
  withTimeout,
  SettleTimeoutError,
} from '../src/device/index';
import type { DeviceEnv } from '../src/device/index';

const GIB = 1024 ** 3;

describe('probeRuntimeCapabilities (moved from webcontainers)', () => {
  test('reports wasm/simd/webgpu/isolation facts without throwing', () => {
    const caps = probeRuntimeCapabilities();
    expect(typeof caps.wasm).toBe('boolean');
    expect(typeof caps.wasmSimd).toBe('boolean');
    expect(typeof caps.webgpu).toBe('boolean');
    expect(typeof caps.crossOriginIsolated).toBe('boolean');
    expect(typeof caps.sharedArrayBuffer).toBe('boolean');
    expect(Array.isArray(caps.backends)).toBe(true);
  });

  test('does not require SharedArrayBuffer or cross-origin isolation', () => {
    const caps = probeRuntimeCapabilities();
    expect(caps.wasm === false || caps.sharedArrayBuffer === true || caps.sharedArrayBuffer === false).toBe(true);
  });

  test('maps each backend onto the realm facts', () => {
    const env: DeviceEnv = { WebAssembly: { validate: () => true }, navigator: { gpu: { requestAdapter: async () => null } } };
    const caps = probeRuntimeCapabilities([{ kind: 'onnx' }], env);
    expect(caps.backends).toEqual([{ kind: 'onnx', available: true, wasmSimd: true, webgpu: true }]);
  });
});

describe('wasm probes', () => {
  test('an empty env has no wasm and no simd, and never throws', () => {
    expect(detectWasm({})).toBe(false);
    expect(detectWasmSimd({})).toBe(false);
    expect(detectBackendEnv({})).toEqual({ wasm: false, wasmSimd: false });
  });

  test('simd follows WebAssembly.validate and a throwing validate reads false', () => {
    expect(detectWasmSimd({ WebAssembly: { validate: () => true } })).toBe(true);
    expect(detectWasmSimd({ WebAssembly: { validate: () => false } })).toBe(false);
    expect(detectWasmSimd({ WebAssembly: { validate: () => { throw new Error('x'); } } })).toBe(false);
    expect(detectWasmSimd({ WebAssembly: {} })).toBe(false);
  });
});

describe('isolation probes', () => {
  test('read the env, never assume', () => {
    expect(detectSharedArrayBuffer({})).toBe(false);
    expect(detectSharedArrayBuffer({ SharedArrayBuffer: class {} })).toBe(true);
    expect(detectCrossOriginIsolated({})).toBe(false);
    expect(detectCrossOriginIsolated({ crossOriginIsolated: true })).toBe(true);
  });
});

describe('memory probes', () => {
  test('device memory is GiB scaled to bytes, undefined when unreported', () => {
    expect(probeDeviceMemoryBytes({ navigator: { deviceMemory: 8 } })).toBe(8 * GIB);
    expect(probeDeviceMemoryBytes({ navigator: { deviceMemory: 0 } })).toBeUndefined();
    expect(probeDeviceMemoryBytes({})).toBeUndefined();
    expect(probeDeviceMemoryBytes({ navigator: null })).toBeUndefined();
  });

  test('RAM falls back to the default', () => {
    expect(probeRamBytes({ navigator: { deviceMemory: 2 } })).toBe(2 * GIB);
    expect(probeRamBytes({})).toBe(DEFAULT_RAM_BYTES);
    expect(DEFAULT_RAM_BYTES).toBe(4 * GIB);
  });

  test('hardware concurrency is undefined unless positive', () => {
    expect(probeHardwareConcurrency({ navigator: { hardwareConcurrency: 12 } })).toBe(12);
    expect(probeHardwareConcurrency({ navigator: { hardwareConcurrency: 0 } })).toBeUndefined();
    expect(probeHardwareConcurrency({})).toBeUndefined();
  });

  test('storage quota resolves 0 without the Storage API and when estimate rejects', async () => {
    await expect(probeStorageQuotaBytes({})).resolves.toBe(0);
    await expect(probeStorageQuotaBytes({ navigator: { storage: { estimate: async () => ({ quota: 500 }) } } })).resolves.toBe(500);
    await expect(probeStorageQuotaBytes({ navigator: { storage: { estimate: async () => { throw new Error('x'); } } } })).resolves.toBe(0);
    await expect(probeStorageQuotaBytes({ navigator: { storage: { estimate: async () => ({}) } } })).resolves.toBe(0);
  });
});

describe('WebGPU / WebNN presence', () => {
  test('hasWebGpu is true only when navigator.gpu is set', () => {
    expect(hasWebGpu({})).toBe(false);
    expect(hasWebGpu({ navigator: {} })).toBe(false);
    expect(hasWebGpu({ navigator: { gpu: null } })).toBe(false);
    expect(hasWebGpu({ navigator: { gpu: { requestAdapter: async () => null } } })).toBe(true);
  });

  test('hasWebNn needs createContext', () => {
    expect(hasWebNn({})).toBe(false);
    expect(hasWebNn({ navigator: { ml: { createContext: async () => ({}) } } })).toBe(true);
  });

  test('probeWebNn tries NPU then GPU and reports the one that answered', async () => {
    const tried: string[] = [];
    const env: DeviceEnv = {
      navigator: {
        ml: {
          createContext: async (o) => {
            tried.push(o?.deviceType ?? '');
            if (o?.deviceType === 'npu') throw new Error('no npu');
            return { ctx: o?.deviceType };
          },
        },
      },
    };
    const probe = await probeWebNn({ env });
    expect(tried).toEqual(['npu', 'gpu']);
    expect(probe).toMatchObject({ supported: true, deviceType: 'gpu' });
  });

  test('probeWebNn reads unsupported when nothing answers', async () => {
    await expect(probeWebNn({ env: {} })).resolves.toEqual({ supported: false });
    const none: DeviceEnv = { navigator: { ml: { createContext: async () => null } } };
    await expect(probeWebNn({ env: none })).resolves.toEqual({ supported: false });
  });
});

describe('watchDeviceLoss', () => {
  const flush = () => new Promise((r) => setTimeout(r, 0));

  test('reports a real loss', async () => {
    const seen: string[] = [];
    watchDeviceLoss({ lost: Promise.resolve({ reason: 'unknown', message: 'reset' }) }, (i) => seen.push(i.message ?? ''));
    await flush();
    expect(seen).toEqual(['reset']);
  });

  test('ignores a deliberate destroy', async () => {
    const seen: unknown[] = [];
    watchDeviceLoss({ lost: Promise.resolve({ reason: 'destroyed' }) }, (i) => seen.push(i));
    await flush();
    expect(seen).toEqual([]);
  });

  test('never throws for a device without `lost` or a throwing handler', async () => {
    expect(() => watchDeviceLoss({}, () => undefined)).not.toThrow();
    watchDeviceLoss({ lost: Promise.resolve({ reason: 'unknown' }) }, () => { throw new Error('boom'); });
    await flush();
  });
});

describe('withTimeout', () => {
  test('rejects a hung promise with a typed error and passes a fast one through', async () => {
    await expect(withTimeout(new Promise<never>(() => undefined), 10, 'x')).rejects.toBeInstanceOf(SettleTimeoutError);
    await expect(withTimeout(Promise.resolve(7), 1000, 'x')).resolves.toBe(7);
  });

  test('a non-positive bound is unbounded', async () => {
    await expect(withTimeout(Promise.resolve(1), 0, 'x')).resolves.toBe(1);
    await expect(withTimeout(Promise.resolve(2), Infinity, 'x')).resolves.toBe(2);
  });
});
