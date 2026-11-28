/**
 * Memory, storage and core-count facts. Facts, never gates: every probe answers a
 * conservative value when the environment has no answer, and none of them throws.
 */

import { navigatorOf, type DeviceEnv } from './env.js';

const GIB = 1024 * 1024 * 1024;

/** RAM hint used when the environment reports none. */
export const DEFAULT_RAM_BYTES = 4 * GIB;

/** `navigator.hardwareConcurrency`, or undefined when unreported. */
export function probeHardwareConcurrency(env?: DeviceEnv): number | undefined {
  const cores = navigatorOf(env)?.hardwareConcurrency;
  return typeof cores === 'number' && cores > 0 ? cores : undefined;
}

/**
 * `navigator.deviceMemory` (GiB, coarse and privacy-bucketed) in bytes, or undefined when
 * the browser does not report it. Callers pick their own fallback.
 */
export function probeDeviceMemoryBytes(env?: DeviceEnv): number | undefined {
  const gib = navigatorOf(env)?.deviceMemory;
  return typeof gib === 'number' && gib > 0 ? gib * GIB : undefined;
}

/** A RAM hint: {@link probeDeviceMemoryBytes}, else {@link DEFAULT_RAM_BYTES}. */
export function probeRamBytes(env?: DeviceEnv): number {
  return probeDeviceMemoryBytes(env) ?? DEFAULT_RAM_BYTES;
}

/**
 * A browser-storage quota hint in bytes. Resolves 0 when the Storage API is absent (Node,
 * locked-down iframes) or rejects.
 */
export async function probeStorageQuotaBytes(env?: DeviceEnv): Promise<number> {
  try {
    const estimate = await navigatorOf(env)?.storage?.estimate?.();
    return typeof estimate?.quota === 'number' && estimate.quota > 0 ? estimate.quota : 0;
  } catch {
    return 0;
  }
}
