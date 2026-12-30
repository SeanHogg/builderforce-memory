import type { Mamba1CpuCache, Mamba1CpuDims } from './mamba1_cpu.js';

/** One layer's continuation, batch-major. Never hold a view into a previous activation. */
export interface Mamba1Carry {
    /** Actual positions available, right-aligned in a fixed (dConv - 1) history. */
    history: number;
    conv: Float32Array;
    scan: Float32Array;
}

export function nextCarry(dims: Mamba1CpuDims, cache: Mamba1CpuCache, previous?: Mamba1Carry): Mamba1Carry {
    const { dInner, dState, dConv, batch, seqLen } = dims;
    const width = dInner * (dConv - 1);
    const fresh = Math.min(width, dInner * seqLen);
    const recurrent = dInner * dState;
    const scan = new Float32Array(batch * recurrent);
    const conv = new Float32Array(batch * width);
    for (let b = 0; b < batch; b++) {
        const end = (b + 1) * seqLen;
        const rowEnd = (b + 1) * width;
        if (previous && fresh < width) {
            conv.set(previous.conv.subarray(b * width + fresh, rowEnd), b * width);
        }
        conv.set(cache.xConvIn.subarray(end * dInner - fresh, end * dInner), rowEnd - fresh);
        scan.set(cache.h.subarray((end - 1) * recurrent, end * recurrent), b * recurrent);
    }
    return { history: Math.min(dConv - 1, (previous?.history ?? 0) + seqLen), conv, scan };
}
