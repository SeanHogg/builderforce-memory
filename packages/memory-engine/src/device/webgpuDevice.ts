/**
 * Acquire a WebGPU DEVICE from a probed adapter with its limits capped. The one place
 * that turns "the adapter's limits" into "the limits to request": the studio's device
 * router and the memory engine's `initWebGPU` differ only in their caps.
 *
 * Unlike the probes this is an action: a rejected `requestDevice` propagates, so the
 * caller decides whether it is fatal (initWebGPU) or reads as "no device" (the router).
 */

import type { GpuAdapterLike } from './env.js';

/** Upper bounds to request. Each is clamped to what the adapter actually offers. */
export interface DeviceLimitCaps {
  maxBufferSize?: number;
  maxStorageBufferBindingSize?: number;
  maxComputeInvocationsPerWorkgroup?: number;
}

/** The `requiredLimits` for `caps`: each cap, or the adapter's own limit when that is lower. */
export function cappedLimits(adapter: GpuAdapterLike, caps: DeviceLimitCaps): Record<string, number> {
  const limits = adapter.limits ?? {};
  const out: Record<string, number> = {};
  for (const key of ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeInvocationsPerWorkgroup'] as const) {
    const cap = caps[key];
    if (cap === undefined) continue;
    out[key] = Math.min(cap, limits[key] ?? cap);
  }
  return out;
}

/** Request a device from `adapter` with `caps`-clamped required limits. Throws on rejection. */
export async function requestWebGpuDevice<D = unknown>(adapter: GpuAdapterLike, caps: DeviceLimitCaps): Promise<D> {
  if (typeof adapter.requestDevice !== 'function') throw new Error('The WebGPU adapter cannot request a device.');
  return (await adapter.requestDevice({ requiredLimits: cappedLimits(adapter, caps) })) as D;
}
