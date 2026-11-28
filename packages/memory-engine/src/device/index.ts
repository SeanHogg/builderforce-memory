/**
 * `@seanhogg/builderforce-memory-engine/device` — the ONE home for device-capability
 * probing. Engine-free: it never imports the engine root or the WGSL kernels, uses no
 * `node:*`, and guards every global, so it is safe in a page, a Worker, a Cloudflare
 * Worker and Node.
 */

export type { DeviceEnv, GpuAdapterLike, GpuLike, MlLike, NavigatorLike, WebAssemblyLike } from './env.js';
export { detectWasm, detectWasmSimd } from './wasm.js';
export { detectSharedArrayBuffer, detectCrossOriginIsolated } from './isolation.js';
export {
  DEFAULT_RAM_BYTES,
  probeHardwareConcurrency,
  probeDeviceMemoryBytes,
  probeRamBytes,
  probeStorageQuotaBytes,
} from './memory.js';
export { SettleTimeoutError, withTimeout } from './settle.js';
export { WEBGPU_ADAPTER_TIMEOUT_MS, hasWebGpu, probeWebGpuAdapter } from './webgpu.js';
export type { WebGpuAdapterProbe, WebGpuProbeOptions, WebGpuProbeReason } from './webgpu.js';
export { cappedLimits, requestWebGpuDevice } from './webgpuDevice.js';
export type { DeviceLimitCaps } from './webgpuDevice.js';
export { watchDeviceLoss } from './deviceLoss.js';
export type { DeviceLossInfo, LossWatchable } from './deviceLoss.js';
export { hasWebNn, probeWebNn } from './webnn.js';
export type { WebNnDeviceType, WebNnProbe, WebNnProbeOptions } from './webnn.js';
export { detectBackendEnv, probeRuntimeCapabilities } from './capabilities.js';
export type { BackendCapability, BackendEnv, RuntimeCapabilityReport } from './capabilities.js';
