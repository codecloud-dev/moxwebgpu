/**
 * Shape ops: transpose (2D), slice (<=4D), concat (along any axis).
 * Reshape is a zero-copy view handled directly on the Tensor class.
 */

import type { OpDef, KernelStep } from '../../graph/lazy.js';
import { numElements, type DType } from '../../core/dtype.js';
import {
  transpose2DWgsl,
  copyWgsl,
  encode2DUniform,
  encodeCopyUniform,
  contiguousStrides,
} from '../codegen.js';
import { normAxis } from './reduce.js';

const COPY_WG = 64;
const TILE = 16;

/** The generic copy kernel decodes at most 4 dimensions (vec4 uniform). */
function assertCopyRank(rank: number, op: string): void {
  if (rank > 4) {
    throw new Error(`moxwebgpu: ${op} supports up to 4D tensors (generic copy kernel limit), got rank ${rank}`);
  }
}

/* ------------------------------------------------------------------ */
/* Transpose (2D)                                                      */
/* ------------------------------------------------------------------ */

export const transposeDef: OpDef = {
  name: 'transpose',
  outShape: (shapes) => {
    const s = shapes[0];
    if (s.length !== 2) {
      throw new Error(`moxwebgpu: transpose currently supports 2D tensors, got rank ${s.length}`);
    }
    return [s[1], s[0]];
  },
  build: (shapes, dtypes) => {
    const dtype: DType = dtypes[0];
    const [rows, cols] = shapes[0];
    const step: KernelStep = {
      key: `transpose:${dtype}`,
      wgsl: transpose2DWgsl(dtype),
      bindings: [{ kind: 'uniform' }, { kind: 'read', input: 0 }, { kind: 'rw', output: true }],
      uniforms: () => encode2DUniform(rows, cols),
      workgroups: () => [Math.ceil(cols / TILE), Math.ceil(rows / TILE), 1],
    };
    return { steps: [step] };
  },
};

/* ------------------------------------------------------------------ */
/* Slice (<=4D): extract a contiguous block                            */
/* ------------------------------------------------------------------ */

export interface SliceAttrs {
  start: number[];
  size: number[];
}

export const sliceDef: OpDef = {
  name: 'slice',
  outShape: (_shapes, attrs) => {
    const inShape = _shapes[0];
    assertCopyRank(inShape.length, 'slice');
    const { start, size } = attrs as unknown as SliceAttrs;
    // 链式 API 已经校验过一次，但 apply(sliceDef, ...) 可被直接调用；
    // 算子层自己再守一次，避免非法坐标变成 WGSL uniform 里的 NaN/越界读取。
    if (!Array.isArray(start) || !Array.isArray(size) ||
        start.length !== inShape.length || size.length !== inShape.length) {
      throw new Error(
        `moxwebgpu: slice requires start/size arrays of rank ${inShape.length}, got ${JSON.stringify({ start, size })}`,
      );
    }
    for (let d = 0; d < inShape.length; d++) {
      if (!Number.isInteger(start[d]) || !Number.isInteger(size[d]) ||
          start[d] < 0 || size[d] < 0 || start[d] + size[d] > inShape[d]) {
        throw new Error(
          `moxwebgpu: slice range [${start}, ${size}] out of bounds for shape [${inShape}]`,
        );
      }
    }
    return [...size];
  },
  build: (shapes, dtypes, attrs) => {
    const dtype: DType = dtypes[0];
    const { start, size } = attrs as unknown as SliceAttrs;
    const inShape = shapes[0];
    const inStrides = contiguousStrides(inShape);
    const inOffset = start.reduce((acc, s, d) => acc + s * inStrides[d], 0);
    const outStrides = contiguousStrides(size);
    const step: KernelStep = {
      key: `copy:${dtype}`,
      wgsl: copyWgsl(dtype),
      bindings: [{ kind: 'uniform' }, { kind: 'read', input: 0 }, { kind: 'rw', output: true }],
      uniforms: () => encodeCopyUniform(size, inStrides, outStrides, inOffset, 0),
      workgroups: () => [Math.ceil(numElements(size) / COPY_WG), 1, 1],
    };
    return { steps: [step] };
  },
};

/* ------------------------------------------------------------------ */
/* Concat (two inputs, any axis)                                       */
/* ------------------------------------------------------------------ */

export const concatDef: OpDef = {
  name: 'concat',
  outShape: (shapes, attrs) => {
    const a = shapes[0];
    const b = shapes[1];
    assertCopyRank(a.length, 'concat');
    if (a.length !== b.length) {
      throw new Error(`moxwebgpu: concat requires matching ranks, got ${a.length} vs ${b.length}`);
    }
    // Negative axes count from the end (numpy-style); an unnormalized axis
    // would index `undefined` and poison the shape with NaN.
    const axis = normAxis(attrs.axis as number, a.length);
    for (let d = 0; d < a.length; d++) {
      if (d !== axis && a[d] !== b[d]) {
        throw new Error(`moxwebgpu: concat shape mismatch on non-axis dim ${d}: ${a[d]} vs ${b[d]}`);
      }
    }
    const out = a.slice();
    out[axis] = a[axis] + b[axis];
    return out;
  },
  build: (shapes, dtypes, attrs) => {
    const dtype: DType = dtypes[0];
    const axis = normAxis(attrs.axis as number, shapes[0].length);
    const outShape = this_outShape(shapes, axis);
    const globalStrides = contiguousStrides(outShape);

    let cum = 0;
    const steps: KernelStep[] = shapes.map((chunkShape, k) => {
      const chunkStrides = contiguousStrides(chunkShape);
      // For the second chunk the input is dense (contiguous), and the
      // destination is strided: coords decode against the chunk shape but
      // walk the global output strides, offset along the concat axis.
      const outOffset = cum * globalStrides[axis];
      cum += chunkShape[axis];
      return {
        key: `copy:${dtype}`,
        wgsl: copyWgsl(dtype),
        bindings: [
          { kind: 'uniform' },
          { kind: 'read', input: k },
          { kind: 'rw', output: true },
        ],
        uniforms: () => encodeCopyUniform(chunkShape, chunkStrides, globalStrides, 0, outOffset),
        workgroups: () => [Math.ceil(numElements(chunkShape) / COPY_WG), 1, 1],
      };
    });
    return { steps };
  },
};

function this_outShape(shapes: number[][], axis: number): number[] {
  const out = shapes[0].slice();
  out[axis] = shapes.reduce((acc, s) => acc + s[axis], 0);
  return out;
}

/* ------------------------------------------------------------------ */
/* Expand (tile a tensor up to a larger shape)                        */
/* ------------------------------------------------------------------ */

const WGSL_DTYPE: Record<DType, string> = { f32: 'f32', i32: 'i32', u32: 'u32' };

/**
 * Broadcast/broadcast-free tiling: output element `i` reads `input[i % N]`.
 * Used by the autograd reducer (sum/mean/softmax backward) to replicate a
 * reduced gradient back to the input's shape.
 */
export const expandDef: OpDef = {
  name: 'expand',
  outShape: (_shapes, attrs) => attrs.shape as number[],
  build: (shapes, dtypes, attrs) => {
    const dtype = dtypes[0];
    const inN = numElements(shapes[0]);
    const outN = numElements(attrs.shape as number[]);
    const dt = WGSL_DTYPE[dtype];
    const wgsl = `
struct U { n: u32, inN: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> input: array<${dt}>;
@group(0) @binding(2) var<storage, read_write> output: array<${dt}>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.n) { return; }
  output[i] = input[i % u.inN];
}`;
    const step: KernelStep = {
      key: `expand:${dtype}`,
      wgsl,
      bindings: [{ kind: 'uniform' }, { kind: 'read', input: 0 }, { kind: 'rw', output: true }],
      uniforms: () => {
        const ab = new ArrayBuffer(16);
        const dv = new DataView(ab);
        dv.setUint32(0, outN, true);
        dv.setUint32(4, inN, true);
        return ab;
      },
      workgroups: () => [Math.ceil(outN / 64), 1, 1],
    };
    return { steps: [step] };
  },
};

