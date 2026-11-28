/**
 * WebNN probes: whether `navigator.ml` is exposed, and the first context a device-type
 * preference list can create. Never throws.
 */

import { navigatorOf, type DeviceEnv } from './env.js';

export type WebNnDeviceType = 'cpu' | 'gpu' | 'npu';

export interface WebNnProbeOptions {
  /** Device types to try, in order. Default NPU, then GPU. */
  deviceTypes?: readonly WebNnDeviceType[];
  powerPreference?: 'default' | 'high-performance' | 'low-power';
  env?: DeviceEnv;
}

export interface WebNnProbe {
  supported: boolean;
  /** The context the first accepted device type created. */
  context?: unknown;
  deviceType?: WebNnDeviceType;
}

/** True when `navigator.ml.createContext` exists. Requests no context. */
export function hasWebNn(env?: DeviceEnv): boolean {
  return typeof navigatorOf(env)?.ml?.createContext === 'function';
}

/** Create a WebNN context for the first device type that accepts one. */
export async function probeWebNn(opts: WebNnProbeOptions = {}): Promise<WebNnProbe> {
  const ml = navigatorOf(opts.env)?.ml;
  if (!ml || typeof ml.createContext !== 'function') return { supported: false };
  for (const deviceType of opts.deviceTypes ?? (['npu', 'gpu'] as const)) {
    try {
      const context = await ml.createContext({ deviceType, powerPreference: opts.powerPreference ?? 'high-performance' });
      if (context) return { supported: true, context, deviceType };
    } catch {
      // try the next device type
    }
  }
  return { supported: false };
}
