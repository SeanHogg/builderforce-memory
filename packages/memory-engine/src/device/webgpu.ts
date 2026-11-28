/**
 * WebGPU probes: the synchronous "is it exposed" check, and the ONE adapter probe every
 * on-device surface reads (page engines, the studio's device router, the memory engine's
 * `initWebGPU`). The adapter probe requests an ADAPTER only — never a device — and never
 * throws: every failure is a record with a `reason`.
 */

import { navigatorOf, type DeviceEnv, type GpuAdapterLike, type GpuLike } from './env.js';
import { SettleTimeoutError, withTimeout } from './settle.js';

/**
 * The longest an adapter request may take. `requestAdapter()` can hang without ever
 * settling (a wedged GPU process, a driver reset); unbounded, every caller that asked "is
 * there WebGPU?" never settled with it. Past this it reads as no WebGPU.
 */
export const WEBGPU_ADAPTER_TIMEOUT_MS = 5_000;

/** `reason` values the probe itself produces; any other string is a caught error's message. */
export type WebGpuProbeReason = 'webgpu_missing' | 'adapter_timeout' | 'no_adapter' | (string & {});

export interface WebGpuProbeOptions {
  powerPreference?: 'high-performance' | 'low-power';
  /** Bound on the adapter request; 0 / non-finite = unbounded. Default {@link WEBGPU_ADAPTER_TIMEOUT_MS}. */
  timeoutMs?: number;
  /** Probe this entry point instead of the env's `navigator.gpu`. */
  gpu?: GpuLike | null;
  env?: DeviceEnv;
}

/** What the adapter offers, read WITHOUT creating a device. */
export interface WebGpuAdapterProbe {
  supported: boolean;
  /** Why it is unsupported (absent when supported). */
  reason?: WebGpuProbeReason;
  /** The error a failed request raised, when one did (for the caller to report or rethrow). */
  error?: unknown;
  /** The live adapter, for a caller that goes on to request a device. */
  adapter?: GpuAdapterLike;
  f16: boolean;
  /** Every feature the adapter lists, when it is iterable. */
  features: readonly string[];
  maxBufferSizeBytes: number;
  maxStorageBufferBindingSizeBytes: number;
  maxComputeInvocationsPerWorkgroup: number;
  /** vendor / architecture / device joined, or '' when the adapter reports none. */
  label: string;
  powerPreference: 'high-performance' | 'low-power';
}

/** This realm's WebGPU entry point, read at call time (SSR safe: none on a server). */
function gpuOf(env?: DeviceEnv): GpuLike | undefined {
  return navigatorOf(env)?.gpu ?? undefined;
}

/**
 * Whether this realm exposes WebGPU at all — synchronous, requests no adapter, so it is
 * safe during render. What the adapter can actually do is {@link probeWebGpuAdapter}'s question.
 */
export function hasWebGpu(env?: DeviceEnv): boolean {
  return gpuOf(env) != null;
}

function unsupported(reason: WebGpuProbeReason, powerPreference: WebGpuAdapterProbe['powerPreference'], error?: unknown): WebGpuAdapterProbe {
  return {
    supported: false,
    reason,
    ...(error !== undefined ? { error } : {}),
    f16: false,
    features: [],
    maxBufferSizeBytes: 0,
    maxStorageBufferBindingSizeBytes: 0,
    maxComputeInvocationsPerWorkgroup: 0,
    label: '',
    powerPreference,
  };
}

const messageOf = (e: unknown): string => (e instanceof Error ? e.message : String(e));

function featureNames(adapter: GpuAdapterLike): string[] {
  const features = adapter.features as unknown as Iterable<string> | undefined;
  return features && typeof features[Symbol.iterator] === 'function' ? [...features] : [];
}

/**
 * Request an adapter and read its record. Never throws and never hangs: no WebGPU, no
 * adapter, a rejected request, or a request that did not settle within `timeoutMs` all
 * read as `supported: false` with the reason (and the raised `error`, if any).
 */
export async function probeWebGpuAdapter(opts: WebGpuProbeOptions = {}): Promise<WebGpuAdapterProbe> {
  const powerPreference = opts.powerPreference ?? 'high-performance';
  const gpu = opts.gpu === undefined ? gpuOf(opts.env) : opts.gpu ?? undefined;
  if (!gpu) return unsupported('webgpu_missing', powerPreference);

  let adapter: GpuAdapterLike | null;
  try {
    adapter = await withTimeout(
      gpu.requestAdapter({ powerPreference }),
      opts.timeoutMs ?? WEBGPU_ADAPTER_TIMEOUT_MS,
      'WebGPU requestAdapter',
    );
  } catch (e) {
    return unsupported(e instanceof SettleTimeoutError ? 'adapter_timeout' : messageOf(e), powerPreference, e);
  }
  if (!adapter) return unsupported('no_adapter', powerPreference);

  try {
    const info = adapter.info;
    return {
      supported: true,
      adapter,
      f16: adapter.features?.has('shader-f16') ?? false,
      features: featureNames(adapter),
      maxBufferSizeBytes: adapter.limits?.maxBufferSize ?? 0,
      maxStorageBufferBindingSizeBytes: adapter.limits?.maxStorageBufferBindingSize ?? 0,
      maxComputeInvocationsPerWorkgroup: adapter.limits?.maxComputeInvocationsPerWorkgroup ?? 0,
      label: [info?.vendor, info?.architecture, info?.device].filter(Boolean).join(' '),
      powerPreference,
    };
  } catch (e) {
    return unsupported(messageOf(e), powerPreference, e);
  }
}
