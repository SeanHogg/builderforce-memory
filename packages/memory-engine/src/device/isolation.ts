/**
 * Cross-origin isolation and SharedArrayBuffer probes. Both are OPTIONAL for the runtimes
 * that read them: reported as facts, never assumed.
 */

import { resolveEnv, type DeviceEnv } from './env.js';

/** True when SharedArrayBuffer is constructible in this realm (optional fast path). */
export function detectSharedArrayBuffer(env?: DeviceEnv): boolean {
  return typeof resolveEnv(env).SharedArrayBuffer !== 'undefined';
}

/** True when the page/worker is cross-origin isolated. */
export function detectCrossOriginIsolated(env?: DeviceEnv): boolean {
  return resolveEnv(env).crossOriginIsolated === true;
}
