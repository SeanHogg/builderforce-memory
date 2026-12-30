import { strict as assert } from 'node:assert';
import { createHash } from 'node:crypto';
import { cpus } from 'node:os';
import { performance } from 'node:perf_hooks';
import {
  cpuModelBackward, cpuModelForward, cpuModelLoss, createMamba1Checkpoint, namedWeights, zeroCpuModelGrads,
} from '../packages/memory-engine/dist/index.js';

const dims = { vocabSize: 256, dModel: 24, dInner: 48, dState: 8, dtRank: 3, dConv: 4, numLayers: 2 };
const weights = zeroCpuModelGrads(dims);
const tensors = namedWeights(weights);
const scope = { tenant: 'benchmark', project: 'index-migration', stream: 'review', modelRevision: 'step-1' };
const text = 'Build revision r4 beside the old project index. Verify document counts and checksums before switching. Retain the old index for rollback. ';
const ids = Buffer.from(text.repeat(5));
const chunk = 8;
const rounds = 5;
let n = 1;
for (const [name, t] of tensors) {
  if (name.endsWith('normWeight') || name === 'final_norm' || name.endsWith('D_vec')) t.fill(1);
  else for (let i = 0; i < t.length; i++) t[i] = Math.sin(n++ * 1.31) * 0.05;
}
const input = ids.subarray(0, 64), targets = ids.subarray(1, 65);
const { loss, grads } = cpuModelBackward(input, targets, weights, dims, 1, input.length);
for (const [name, t] of tensors) {
  const gradient = grads.get(name);
  for (let i = 0; i < t.length; i++) t[i] -= 0.01 * gradient[i];
}
const after = cpuModelLoss(input, targets, weights, dims, 1, input.length);
assert.ok(after < loss, 'the training step must reduce loss');
const hash = createHash('sha256');
let weightsBytes = 0;
for (const t of tensors.values()) {
  weightsBytes += t.byteLength;
  hash.update(t);
}
const started = performance.now();
const checkpoint = createMamba1Checkpoint(scope.modelRevision, dims, weights);
const copyMs = performance.now() - started;
console.log('Fixture', JSON.stringify({ cpu: cpus()[0].model, node: process.version, threads: 1, dims, chunk, rounds,
  loss, after, weightsBytes, sha256: hash.digest('hex'), copyMs }));

const replay = checkpoint.open(scope);
const stateBytes = 4 * dims.numLayers * dims.dInner * (dims.dState + dims.dConv - 1);
let identicalLogits = 0;
for (let end = chunk; end <= 512; end += chunk) {
  const full = cpuModelForward(ids.subarray(0, end), weights, dims, 1, end);
  const part = replay.advance(scope, ids.subarray(end - chunk, end));
  assert.deepEqual(new Uint32Array(part.buffer), new Uint32Array(full.buffer, full.byteLength - part.byteLength));
  identicalLogits += part.length;
  assert.equal(replay.stateBytes, stateBytes);
  assert.equal(replay.length, end);
  assert.throws(() => replay.advance(scope, [4, -1]));
  assert.throws(() => replay.reset({ ...scope, project: 'other' }));
  assert.equal(replay.length, end);
}
replay.reset(scope);
assert.equal(replay.stateBytes, 0);
console.log('Regression', JSON.stringify({ identicalLogits, stateBytes, rollbackChecks: 128 }));

function run(size, incremental) {
  const begin = performance.now();
  const session = incremental ? checkpoint.open(scope) : null;
  let last;
  for (let end = chunk; end <= size; end += chunk) {
    const part = ids.subarray(incremental ? end - chunk : 0, end);
    last = incremental ? session.advance(scope, part) : cpuModelForward(part, weights, dims, 1, end);
  }
  const elapsed = performance.now() - begin;
  assert.ok(Number.isFinite(last.at(-1)));
  return elapsed;
}
function range(rows) {
  rows.sort((a, b) => a - b);
  return { min: rows[0], median: rows[2], max: rows.at(-1) };
}
for (const size of [32, 128, 512]) {
  run(size, false);
  run(size, true);
  const full = [], incremental = [];
  for (let repeat = 0; repeat < rounds; repeat++) {
    for (const mode of (repeat % 2 ? [true, false] : [false, true])) {
      (mode ? incremental : full).push(run(size, mode));
    }
  }
  console.log('Prefix replay', JSON.stringify({ size, fullPositions: (size / chunk + 1) * size / 2,
    incrementalPositions: size, fullMs: range(full), incrementalMs: range(incremental) }));
}
