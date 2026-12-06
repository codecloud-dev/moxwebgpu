/**
 * Autograd shape-level tests — no GPU required.
 *
 * `backward()` only builds the lazy gradient graph; it never touches the
 * device until a gradient is materialized. So we can validate gradient
 * *shapes* (incl. broadcast reduction) in plain Node. Numerical correctness
 * is covered by tests/gpu/autograd.test.ts (finite differences, CI).
 */

/**
 * Autograd shape-level tests — no GPU required.
 *
 * `backward()` only builds the lazy gradient graph; it never touches the
 * device until a gradient is materialized. So we can validate gradient
 * *shapes* (incl. broadcast reduction) in plain Node. Numerical correctness
 * is covered by tests/gpu/autograd.test.ts (finite differences, CI).
 *
 * We install the op surface manually (instead of importing src/index.js)
 * because index.js pulls in core/buffer.ts, which references the browser
 * global `GPUBufferUsage` at module load.
 */

import { describe, it, expect } from 'vitest';
import { Tensor } from '../../src/tensor/tensor.js';
import { installTensorOps } from '../../src/tensor/ops/index.js';
import { installBackward } from '../../src/tensor/ops/backward.js';
import { backward } from '../../src/graph/autograd.js';
import type { MoxContext } from '../../src/core/context.js';

installTensorOps(Tensor.prototype);
installBackward();

const ctx = {} as MoxContext;

function leaf(shape: number[], reqGrad = true): Tensor {
  const t = new Tensor(ctx, shape, 'f32', null, null);
  t.requiresGrad = reqGrad;
  return t;
}

describe('autograd (shape-level, no GPU)', () => {
  it('backward populates .grad on requiresGrad leaves', () => {
    const a = leaf([2, 3]);
    const b = leaf([2, 3]);
    const loss = a.add(b).sum();
    loss.backward();
    expect(a.grad).not.toBeNull();
    expect(a.grad!.shape).toEqual([2, 3]);
    expect(b.grad!.shape).toEqual([2, 3]);
  });

  it('matmul backward shapes', () => {
    const a = leaf([4, 5]);
    const b = leaf([5, 6]);
    const loss = a.matmul(b).sum();
    loss.backward();
    expect(a.grad!.shape).toEqual([4, 5]);
    expect(b.grad!.shape).toEqual([5, 6]);
  });

  it('broadcast binary backward reduces grad to each operand shape', () => {
    const a = leaf([4, 5]); // [M,K]
    const b = leaf([5]); // row-broadcast
    const loss = a.mul(b).sum();
    loss.backward();
    expect(a.grad!.shape).toEqual([4, 5]);
    expect(b.grad!.shape).toEqual([5]);
  });

  it('softmax backward shape preserved', () => {
    const a = leaf([3, 4]);
    const loss = a.softmax().sum();
    loss.backward();
    expect(a.grad!.shape).toEqual([3, 4]);
  });

  it('softmax backward builds for 1-D input (scalar correction term)', () => {
    const a = leaf([5]);
    a.softmax().sum().backward();
    expect(a.grad!.shape).toEqual([5]);
  });

  it('col-broadcast backward reduces trailing axes', () => {
    // Regression: sumTo used to only drop leading axes, so a column-broadcast
    // operand ([M] against [M,K]) got a [1]-shaped gradient instead of [M].
    const a = leaf([4, 5]);
    const b = leaf([4]);
    const loss = a.mul(b).sum();
    loss.backward();
    expect(a.grad!.shape).toEqual([4, 5]);
    expect(b.grad!.shape).toEqual([4]);
  });

  it('gradient only computed for requiresGrad leaves', () => {
    const a = leaf([2], false);
    const b = leaf([2]);
    const loss = a.add(b).sum();
    loss.backward();
    expect(a.grad).toBeNull();
    expect(b.grad).not.toBeNull();
  });

  it('grad is itself a lazy, differentiable tensor', () => {
    const a = leaf([2, 3]);
    const loss = a.mul(a).sum();
    loss.backward();
    expect(a.grad).not.toBeNull();
    expect(a.grad!.shape).toEqual([2, 3]);
  });

  it('rejects an indirect cycle in the backward graph', () => {
    const x = leaf([2]);
    const a = x.add(1);
    const b = a.mul(2);
    const c = b.mul(3);
    // Close the loop: c -> a -> b -> c. Such a graph has no topological order.
    a.node!.inputs = [c.node!];
    expect(() => backward(c)).toThrow(/cycle/);
  });

  it('accepts a diamond DAG with a shared node', () => {
    const x = leaf([3]);
    const left = x.mul(2);
    const right = x.mul(3);
    const loss = left.add(right).sum();
    expect(() => backward(loss)).not.toThrow();
    expect(x.grad!.shape).toEqual([3]);
  });
});
