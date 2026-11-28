/**
 * The aggregate synchronous capability report: what the current realm can run, assembled
 * from the individual probes. SharedArrayBuffer and cross-origin isolation are OPTIONAL
 * for the runtimes that read this — reported, never assumed.
 */

import type { DeviceEnv } from './env.js';
import { detectCrossOriginIsolated, detectSharedArrayBuffer } from './isolation.js';
import { detectWasm, detectWasmSimd } from './wasm.js';
import { hasWebGpu } from './webgpu.js';

export interface BackendEnv {
  wasm: boolean;
  wasmSimd: boolean;
}

export interface BackendCapability<K extends string = string> {
  kind: K;
  available: boolean;
  wasmSimd: boolean;
  webgpu: boolean;
}

export interface RuntimeCapabilityReport<K extends string = string> extends BackendEnv {
  webgpu: boolean;
  crossOriginIsolated: boolean;
  sharedArrayBuffer: boolean;
  backends: BackendCapability<K>[];
}

/** Shared wasm / wasm-SIMD detection for backend probes (onnx, wllama). */
export function detectBackendEnv(env?: DeviceEnv): BackendEnv {
  const wasm = detectWasm(env);
  return { wasm, wasmSimd: wasm && detectWasmSimd(env) };
}

export function probeRuntimeCapabilities<K extends string = string>(
  backends: readonly { kind: K }[] = [],
  env?: DeviceEnv,
): RuntimeCapabilityReport<K> {
  const { wasm, wasmSimd } = detectBackendEnv(env);
  const webgpu = hasWebGpu(env);
  return {
    wasm,
    wasmSimd,
    webgpu,
    crossOriginIsolated: detectCrossOriginIsolated(env),
    sharedArrayBuffer: detectSharedArrayBuffer(env),
    backends: backends.map((b) => ({ kind: b.kind, available: wasm, wasmSimd, webgpu })),
  };
}
