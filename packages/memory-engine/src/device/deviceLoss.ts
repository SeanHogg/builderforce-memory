/**
 * ONE decision for WebGPU device loss: attach a `GPUDevice.lost` handler that ignores a
 * deliberate `device.destroy()` (which also resolves `lost`, with reason `destroyed`).
 * Structurally typed so it serves a real `GPUDevice` and a test double alike.
 */

export interface DeviceLossInfo {
  reason?: string;
  message?: string;
}

export interface LossWatchable {
  lost?: Promise<DeviceLossInfo>;
}

/**
 * Call `onLost` when `device` is lost for any reason but an explicit destroy. Never
 * throws: a device without `lost`, or a throwing handler, is swallowed (a loss hook is
 * not worth taking the caller down).
 */
export function watchDeviceLoss(device: LossWatchable, onLost: (info: DeviceLossInfo) => void): void {
  const lost = device?.lost;
  if (!lost || typeof lost.then !== 'function') return;
  lost.then(
    (info) => {
      if (info?.reason === 'destroyed') return;
      try {
        onLost(info);
      } catch {
        /* a loss hook must never surface as an unhandled rejection */
      }
    },
    () => undefined,
  );
}
