/**
 * WebAssembly feature probes. Best-effort and never throwing: a facts-not-gates answer
 * of `false` when the engine cannot confirm the feature.
 */

import { resolveEnv, type DeviceEnv } from './env.js';

/**
 * A minimal module using a SIMD128 instruction (the wasm-feature-detect probe).
 * `WebAssembly.validate` accepts it only on engines that support SIMD.
 */
const SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
]);

/** True when WebAssembly exists in this realm. */
export function detectWasm(env?: DeviceEnv): boolean {
  return typeof resolveEnv(env).WebAssembly !== 'undefined';
}

/** True when the engine validates a module using a WASM SIMD opcode. */
export function detectWasmSimd(env?: DeviceEnv): boolean {
  const wasm = resolveEnv(env).WebAssembly;
  if (!wasm || typeof wasm.validate !== 'function') return false;
  try {
    return wasm.validate(SIMD_PROBE) === true;
  } catch {
    return false;
  }
}
