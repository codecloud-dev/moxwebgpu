/**
 * MoxContext: one GPU device + every cache the framework needs.
 * Created through `mox.init()` — the single entry point of the library.
 */

import { BufferPool } from './buffer.js';
import { MoxProfiler } from './profiler.js';
import { PipelineCache } from '../graph/pipelineCache.js';
import { Scheduler } from '../graph/scheduler.js';
import { Tensor, type TensorLike, type TensorOptions } from '../tensor/tensor.js';
import { Kernel, type KernelOptions } from './kernel.js';
import type { GpuDataBuffer } from './buffer.js';
import type { DType } from './dtype.js';
import { withAsyncOptions, type AsyncOptions } from '../util/asyncOptions.js';

export interface MoxInitOptions extends AsyncOptions {
  /** Provide your own adapter (skip requestAdapter). */
  adapter?: GPUAdapter;
  powerPreference?: GPUPowerPreference;
  /** Extra options forwarded to requestAdapter. */
  requestAdapterOptions?: GPURequestAdapterOptions;
}

export class MoxContext {
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly queue: GPUQueue;
  readonly pool: BufferPool;
  readonly pipelines: PipelineCache;
  readonly scheduler: Scheduler;
  /** Optional kernel profiler. Null until enableProfiler() is called (zero hot-path cost). */
  profiler: MoxProfiler | null = null;
  /**
   * Rejects with a descriptive error once the GPU device is lost. Pending
   * GPU reads race against this so a lost device (GPU reset / driver crash)
   * fails fast instead of leaving `mapAsync()` — and the caller — hanging
   * forever.
   */
  readonly deviceLost: Promise<never>;

  private constructor(adapter: GPUAdapter, device: GPUDevice) {
    this.adapter = adapter;
    this.device = device;
    this.queue = device.queue;
    this.pool = new BufferPool(device);
    this.pipelines = new PipelineCache(device);
    this.scheduler = new Scheduler(this);
    this.deviceLost = new Promise<never>((_resolve, reject) => {
      device.lost.then((info) => {
        const detail = info.message ? `: ${info.message}` : '';
        reject(new Error(`moxwebgpu: GPU device lost (${info.reason})${detail}`));
      });
    });
    // Attach a no-op handler so the rejection never surfaces as an unhandled
    // rejection while no GPU read is in flight.
    this.deviceLost.catch(() => {});
  }

  /** Request an adapter + device and build the context. */
  static async init(options: MoxInitOptions = {}): Promise<MoxContext> {
    return withAsyncOptions(async () => {
      if (typeof navigator === 'undefined' || !navigator.gpu) {
        throw new Error(
          'moxwebgpu: WebGPU is not available here. moxwebgpu targets browsers with WebGPU (Chrome/Edge 113+). ' +
            'For Node.js, run inside a WebGPU-enabled runtime.',
        );
      }
      const adapter =
        options.adapter ??
        (await navigator.gpu.requestAdapter({
          powerPreference: options.powerPreference,
          ...(options.requestAdapterOptions ?? {}),
        }));
      if (!adapter) {
        throw new Error('moxwebgpu: no suitable GPU adapter (WebGPU device unavailable or blocklisted)');
      }
      const device = await adapter.requestDevice();
      return new MoxContext(adapter, device);
    }, options);
  }

  /** Create a leaf tensor from JS data. */
  tensor(data: TensorLike, options: TensorOptions = {}): Tensor {
    return Tensor.fromData(this, data, options);
  }

  /** Wrap a raw WGSL compute kernel. */
  kernel(code: string, options: KernelOptions = {}): Kernel {
    return new Kernel(this, code, options);
  }

  /** Copy a GPU buffer back to the CPU. */
  async readback(buf: GpuDataBuffer, options?: AsyncOptions): Promise<Float32Array | Int32Array | Uint32Array> {
    return this.scheduler.readback(buf, options);
  }

  /**
   * Rebuild the device + all caches after a `device.lost` event.
   * WebGPU devices cannot be revived in place — a lost device must be
   * re-requested from the adapter. This returns a fresh context; callers
   * holding the old one must re-upload tensors (leaf GPU data dies with the
   * old device). A callback hook lets apps swap their `gpu` reference.
   */
  async reinitialize(options: MoxInitOptions = {}): Promise<MoxContext> {
    return withAsyncOptions(async () => {
      if (typeof navigator === 'undefined' || !navigator.gpu) {
        throw new Error('moxwebgpu: WebGPU is unavailable; cannot reinitialize');
      }
      const adapter = options.adapter ?? (await navigator.gpu.requestAdapter({
        powerPreference: options.powerPreference,
        ...(options.requestAdapterOptions ?? {}),
      }));
      if (!adapter) throw new Error('moxwebgpu: reinitialize failed — no adapter available');
      const device = await adapter.requestDevice();
      return new MoxContext(adapter, device);
    }, options);
  }

  /** Turn on the built-in kernel profiler (idempotent; returns the instance). */
  enableProfiler(): MoxProfiler {
    if (!this.profiler) this.profiler = new MoxProfiler();
    return this.profiler;
  }

  /** Adapter summary for logs / about screens. */
  info(): { vendor?: string; architecture?: string; device?: string; description?: string } {
    const info = this.adapter.info ?? {};
    return {
      vendor: info.vendor,
      architecture: info.architecture,
      device: info.device,
      description: info.description,
    };
  }

  /** Release every pooled buffer and destroy the device. */
  destroy(): void {
    this.pool.destroy();
    this.device.destroy();
  }
}

/** Public entry: `const gpu = await mox.init()`. */
export const mox = {
  init: (options: MoxInitOptions = {}): Promise<MoxContext> => MoxContext.init(options),
};
