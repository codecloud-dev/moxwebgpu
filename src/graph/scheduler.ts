/**
 * The scheduler: walks a lazy DAG topologically and submits GPU passes.
 *
 * Resource strategy:
 *  - input leaf tensors upload once (data lives on the Tensor)
 *  - intermediate buffers come from the pool and are recycled as soon as
 *    their consumer count drops to zero
 *  - executed nodes are "materialized": their buffer is attached to the
 *    node, so re-reading a tensor never recomputes
 */

import type { MoxContext } from '../core/context.js';
import type { GpuDataBuffer } from '../core/buffer.js';
import type { Tensor } from '../tensor/tensor.js';
import { numElements, makeTypedArray, viewTypedArray } from '../core/dtype.js';
import type { LazyNode, BindingSpec } from './lazy.js';
import { topoSort } from './lazy.js';
import { withAsyncOptions, type AsyncOptions } from '../util/asyncOptions.js';

export class Scheduler {
  private ctx: MoxContext;

  constructor(ctx: MoxContext) {
    this.ctx = ctx;
  }

  /**
   * Execute the subgraph rooted at `t` (if needed) and return its GPU buffer.
   * Idempotent: already-materialized tensors return their existing buffer.
   */
  materialize(t: Tensor): GpuDataBuffer {
    if (t.data) return t.data;
    const root = t.node;
    if (!root) throw new Error('moxwebgpu: tensor has neither data nor a lazy node');
    if (root.buffer) return root.buffer;

    const order = topoSort(root);
    for (const n of order) {
      if (!n.buffer) this.runNode(n);
    }
    return root.buffer!;
  }

  private runNode(n: LazyNode): void {
    const { device, queue } = this.ctx;

    // Resolve input buffers (materializing leaf tensors on first use).
    const inputBuffers: GpuDataBuffer[] = [];
    const nodeInputs: LazyNode[] = [];
    for (const input of n.inputs) {
      if (input.kind === 'leaf') {
        inputBuffers.push(this.ctx.scheduler.materialize(input.tensor as Tensor));
      } else {
        nodeInputs.push(input);
        inputBuffers.push(input.buffer!);
      }
    }
    // Shapes/dtypes as recorded at graph-construction time: a reshape view
    // of a node-backed tensor carries its own shape, and the op plan must
    // be built from the view's shape (the source node's shape can differ —
    // e.g. matmul would see k=undefined and dispatch a zero-iteration loop).
    const inputShapes =
      n.inputShapes ??
      n.inputs.map((i) => (i.kind === 'leaf' ? (i.tensor as Tensor).shape : i.shape));
    const inputDtypes = n.inputs.map((i) => (i.kind === 'leaf' ? (i.tensor as Tensor).dtype : i.dtype));
    const plan = n.op.build(inputShapes, inputDtypes, n.attrs);

    const output = this.ctx.pool.acquire(Math.max(1, numElements(n.shape)), n.dtype);
    // Latest temp written (read by the next step via `read { temp: true }`).
    let prevTemp: GpuDataBuffer | null = null;
    // Every intermediate temp this op allocates — multi-step ops may write
    // several (e.g. phase1 temp + softmax-style scratch); all are recycled.
    const tempBufs: GpuDataBuffer[] = [];
    const scratchUbos: GPUBuffer[] = [];

    const encoder = device.createCommandEncoder();

    for (let s = 0; s < plan.steps.length; s++) {
      const step = plan.steps[s];
      const isLast = s === plan.steps.length - 1;
      // A step writes the final output if it is the last step, or if it
      // explicitly declares an `output` binding (e.g. concat writes every
      // chunk straight into the output at different offsets).
      const writesOutput =
        isLast || step.bindings.some((b) => b.kind === 'rw' && b.output === true);
      const outBuf: GpuDataBuffer = writesOutput
        ? output
        : (() => {
            const temp = this.ctx.pool.acquire(
              Math.max(1, step.tempOutputElements!(n.shape)),
              step.tempOutputDtype ?? n.dtype,
            );
            tempBufs.push(temp);
            return temp;
          })();

      const entries: GPUBindGroupEntry[] = [];
      for (const b of step.bindings as BindingSpec[]) {
        const bindingIndex = entries.length;
        if (b.kind === 'uniform') {
          const data = step.uniforms!();
          const ubo = this.ctx.pool.acquireUniform(data.byteLength);
          queue.writeBuffer(ubo, 0, data, 0, data.byteLength);
          scratchUbos.push(ubo);
          entries.push({ binding: bindingIndex, resource: { buffer: ubo } });
        } else if (b.kind === 'read') {
          const buf = b.temp ? prevTemp! : inputBuffers[b.input!];
          entries.push({ binding: bindingIndex, resource: { buffer: buf.buffer } });
        } else {
          if (b.temp) {
            prevTemp = outBuf; // this step writes the temp the next step reads
          }
          entries.push({ binding: bindingIndex, resource: { buffer: outBuf.buffer } });
        }
      }

      const pipeline = this.ctx.pipelines.get(step.wgsl, step.entryPoint ?? 'main');
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries,
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      const [wx, wy, wz] = step.workgroups(n.shape);
      const endDispatch = this.ctx.profiler?.beginDispatch(n.op.name, [wx, wy || 1, wz || 1]);
      pass.dispatchWorkgroups(wx, wy || 1, wz || 1);
      pass.end();
      endDispatch?.();
    }

    queue.submit([encoder.finish()]);

    // Recycle the per-dispatch uniform blocks (same-queue-timeline reuse is
    // safe), every intermediate temp buffer, and inputs whose consumers are
    // exhausted.
    for (const ubo of scratchUbos) {
      this.ctx.pool.releaseUniform(ubo);
    }
    for (const nodeInput of nodeInputs) {
      nodeInput.consumers--;
      if (nodeInput.consumers === 0 && nodeInput.buffer) {
        this.ctx.pool.release(nodeInput.buffer);
        nodeInput.buffer = null;
      }
    }
    for (const temp of tempBufs) {
      this.ctx.pool.release(temp);
    }

    n.buffer = output;
  }

  /** Copy a GPU buffer back to the CPU as a typed array. */
  async readback(buf: GpuDataBuffer, options?: AsyncOptions): Promise<Float32Array | Int32Array | Uint32Array> {
    return withAsyncOptions(() => this.readOnce(buf), options);
  }

  private async readOnce(buf: GpuDataBuffer): Promise<Float32Array | Int32Array | Uint32Array> {
    const { device, queue } = this.ctx;
    if (buf.elements === 0) return makeTypedArray(buf.dtype, 0);
    // Pooled GPUBuffers are rounded up to a power-of-two bucket, so the raw
    // size includes padding that was never written. Copy only the logical
    // payload: copying the whole bucket reads uninitialised GPU memory into
    // the staging buffer for nothing (and makes every readback O(bucket)).
    // This mirrors Kernel.run()'s `Math.min(gpuBuf.size, logical * bytes)`.
    const bytes = Math.min(buf.buffer.size, buf.byteSize);
    const staging = device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      label: 'moxwebgpu-staging',
    });
    let mapped = false;
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buf.buffer, 0, staging, 0, bytes);
      queue.submit([encoder.finish()]);
      // Race the device-lost promise: on device loss mapAsync never settles.
      await Promise.race([staging.mapAsync(GPUMapMode.READ), this.ctx.deviceLost]);
      mapped = true;
      const raw = new Uint8Array(staging.getMappedRange());
      const out = makeTypedArray(buf.dtype, buf.elements);
      out.set(viewTypedArray(buf.dtype, raw.buffer, raw.byteOffset, buf.elements));
      return out;
    } finally {
      if (mapped) staging.unmap();
      staging.destroy();
    }
  }
}
