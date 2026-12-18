/**
 * moxwebgpu — a WebGPU compute (GPGPU) framework.
 *
 * Two layers, one call style:
 *   - High level: lazy, chainable tensors with a full op set
 *   - Low level: raw WGSL kernels with pipeline caching
 *
 *   const gpu = await mox.init();
 *   const c = await gpu.tensor([[1,2],[3,4]]).matmul(gpu.tensor([[5,6],[7,8]])).toArray();
 */

// ---- core ----
export { MoxContext, mox, type MoxInitOptions } from './core/context.js';
export { Kernel, type KernelOptions, type RunOptions } from './core/kernel.js';
export {
  BufferPool, GpuDataBuffer, STORAGE_USAGE, UNIFORM_USAGE, STAGING_USAGE,
} from './core/buffer.js';
export {
  DTYPES, dtypeInfo, makeTypedArray, asTypedArray, numElements,
  type DType, type DTypeInfo,
} from './core/dtype.js';

// ---- tensor ----
export { Tensor, type TensorLike, type TensorOptions } from './tensor/tensor.js';
export type { OpDef, KernelStep, LazyNode, OpPlan, BindingSpec, BackwardFn, OpAttrs } from './graph/lazy.js';
export type { AsyncOptions } from './util/asyncOptions.js';
export { createNode, topoSort } from './graph/lazy.js';
export { Scheduler } from './graph/scheduler.js';
export { PipelineCache } from './graph/pipelineCache.js';
export { MoxProfiler, type KernelStat, type ProfilerReport } from './core/profiler.js';

// ---- training (optimizers / checkpoint / weight loading / quantization) ----
export {
  Optimizer, SGD, Adam, saveCheckpoint, loadCheckpoint,
  tensorToArray, tensorFromArray,
  type SerializedTensor, type SerializedOptimizer, type Checkpoint,
} from './training/optimizer.js';
export {
  parseSafetensors, listSafetensors, readTensor, loadTensor, loadAll,
  type SafetensorsHeader,
} from './training/safetensors.js';
export {
  quantizeInt8, dequantizeInt8, serializeInt8, deserializeInt8, type QuantizedTensor,
} from './training/quantize.js';

// ---- autograd ----
export { backward, sumTo } from './graph/autograd.js';

// ---- codegen (for building custom ops) ----
export * from './tensor/codegen.js';

// ---- WebGL2 fallback backend ----
// 当 WebGPU 不可用时用同一套张量风格 API 跑在 WebGL2 上。按需引入，不影响主路径。
export { detectBackend, hasWebGl2, planBackend, GlRuntime, GlTensor, layout } from './gl/index.js';
export type { BackendCapabilities, BackendKind, BackendInfo, GlShape } from './gl/index.js';

// ---- replaceable backend slots (MFP v1 bundle model) ----
export {
  BackendSlots,
  isReservedBackendSlot,
  OFFICIAL_BUNDLE_OWNER,
  OFFICIAL_MARKET_ID,
  type BackendSlot,
} from './util/backendSlots.js';

// ---- adapter capability probing (2026 WebGPU baseline+) ----
export {
  TRANSIENT_ATTACHMENT_USAGE,
  createRenderPipelineAsync,
  dispatchForElements,
  probeAdapterMemory,
  withTransientAttachment,
  withoutTransientAttachment,
  type AdapterLike,
  type AdapterLimitsLike,
  type AdapterMemoryReport,
  type DeviceLike,
} from './util/adapterCaps.js';

// ---- version ----
// 由 tsup 构建期注入（见 tsup.config.ts 的 define），与 package.json 的 version 保持一致。
export const MOXWEBGPU_VERSION = __MOXWEBGPU_VERSION__;

import { Tensor } from './tensor/tensor.js';
import { installTensorOps } from './tensor/ops/index.js';
import { installBackward } from './tensor/ops/backward.js';

// Install the unified chainable op API (add/matmul/sum/softmax/...) once.
installTensorOps(Tensor.prototype);
// Attach reverse-mode gradients to the built-in ops.
installBackward();
