/**
 * The environment every device probe reads, and the structural types it reads it through.
 *
 * Every probe takes an optional {@link DeviceEnv}; omitted, it reads `globalThis`. That is
 * the one seam that makes a probe testable (hand it a fake) and safe in every realm (a
 * page, a Worker, a Cloudflare Worker, Node): each probe reads what it needs from the env
 * defensively and answers the conservative value when the global is missing. The DOM lib
 * does not carry WebGPU / WebNN / `deviceMemory`, so the shapes are declared here.
 */

/** The slice of a WebGPU adapter the probes read. */
export interface GpuAdapterLike {
  features?: { has(name: string): boolean };
  limits?: {
    maxBufferSize?: number;
    maxStorageBufferBindingSize?: number;
    maxComputeInvocationsPerWorkgroup?: number;
  };
  info?: { vendor?: string; architecture?: string; device?: string; description?: string };
  requestDevice?(descriptor?: unknown): Promise<unknown>;
}

/** The slice of `navigator.gpu` the probes read. */
export interface GpuLike {
  requestAdapter(options?: { powerPreference?: 'high-performance' | 'low-power' }): Promise<GpuAdapterLike | null>;
}

/** The slice of `navigator.ml` (WebNN) the probes read. */
export interface MlLike {
  createContext(options?: { deviceType?: 'cpu' | 'gpu' | 'npu'; powerPreference?: 'default' | 'high-performance' | 'low-power' }): Promise<unknown>;
}

/** The slice of `navigator` the probes read. */
export interface NavigatorLike {
  gpu?: GpuLike | null;
  ml?: MlLike | null;
  hardwareConcurrency?: number;
  deviceMemory?: number;
  storage?: { estimate?: () => Promise<{ quota?: number }> };
}

/** The slice of `WebAssembly` the probes read. */
export interface WebAssemblyLike {
  validate?: (bytes: Uint8Array) => boolean;
}

/** A `globalThis`-like environment. Pass a fake in tests; omit it in production. */
export interface DeviceEnv {
  navigator?: NavigatorLike | null;
  WebAssembly?: WebAssemblyLike;
  SharedArrayBuffer?: unknown;
  crossOriginIsolated?: boolean;
}

/** The env a probe reads: the one given, else this realm's `globalThis`. */
export function resolveEnv(env?: DeviceEnv): DeviceEnv {
  return env ?? (globalThis as DeviceEnv);
}

/** `navigator` of the env, or undefined (SSR, a Worker without it, Node). */
export function navigatorOf(env?: DeviceEnv): NavigatorLike | undefined {
  return resolveEnv(env).navigator ?? undefined;
}
