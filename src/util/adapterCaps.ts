/**
 * WebGPU 适配器能力探测与异步管线工具。
 *
 * 2026 年的 WebGPU 已经从「能不能跑」进入 compute / render bundle / 显存预算
 * 阶段。这里只做宿主无关的能力探测与保守推断，不编造 `adapter.info` 之外的
 * 显存总量：真正可用的显存预算来自 limits，浏览器没有公开总显存 API。
 */

/** WebGPU `GPUTextureUsage.TRANSIENT_ATTACHMENT`（规范值，不依赖全局常量）。 */
export const TRANSIENT_ATTACHMENT_USAGE = 0x400;

export interface AdapterLimitsLike {
  maxBufferSize?: number
  maxStorageBufferBindingSize?: number
  maxTextureDimension2D?: number
  maxTextureDimension3D?: number
  maxComputeWorkgroupsPerDimension?: number
  maxComputeInvocationsPerWorkgroup?: number
}

export interface AdapterLike {
  limits?: AdapterLimitsLike
  features?: Iterable<string> | Set<string>
  info?: { vendor?: string; architecture?: string; device?: string; description?: string }
  requestAdapterInfo?: () => Promise<unknown>
}

export interface DeviceLike {
  createRenderPipelineAsync?: (descriptor: unknown) => Promise<unknown>
  createRenderPipeline: (descriptor: unknown) => unknown
}

export interface AdapterMemoryReport {
  maxBufferSize: number
  maxStorageBufferBindingSize: number
  maxTextureDimension2D: number
  maxTextureDimension3D: number
  maxComputeWorkgroupsPerDimension: number
  maxComputeInvocationsPerWorkgroup: number
  transientAttachmentSupported: boolean
  features: string[]
  /** 相对容量评分，仅用于同代设备横向比较，不是字节数。 */
  score: number
  vendor: string
  architecture: string
}

/** 把 usage 位标上 transient attachment 提示；已带则原样返回。 */
export function withTransientAttachment(usage: number): number {
  return usage | TRANSIENT_ATTACHMENT_USAGE
}

/** 去掉 transient attachment 提示，便于不支持时降级。 */
export function withoutTransientAttachment(usage: number): number {
  return usage & ~TRANSIENT_ATTACHMENT_USAGE
}

function finite(value: unknown, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : fallback
}

/**
 * 读取 adapter 的可承诺 limits / features。
 * 没有 `adapter.info` 时明确返回 `unknown`，不把 UA 字符串当显卡型号。
 */
export function probeAdapterMemory(adapter: AdapterLike): AdapterMemoryReport {
  const limits = adapter.limits ?? {}
  const maxBufferSize = finite(limits.maxBufferSize)
  const maxStorageBufferBindingSize = finite(limits.maxStorageBufferBindingSize)
  const maxTextureDimension2D = finite(limits.maxTextureDimension2D)
  const maxTextureDimension3D = finite(limits.maxTextureDimension3D)
  const workgroups = finite(limits.maxComputeWorkgroupsPerDimension)
  const invocations = finite(limits.maxComputeInvocationsPerWorkgroup)
  const features = adapter.features ? [...adapter.features] : []
  const vendor = adapter.info?.vendor ?? 'unknown'
  const architecture = adapter.info?.architecture ?? 'unknown'

  // 用对数压缩各维度，避免单个超大 limit 主导评分。
  const part = (v: number, floor: number) => (v > 0 ? Math.log2(Math.max(v, floor)) : 0)
  const score = Math.round(
    part(maxBufferSize, 2 ** 24) * 2 +
      part(maxStorageBufferBindingSize, 2 ** 24) * 2 +
      part(maxTextureDimension2D, 4096) +
      part(maxTextureDimension3D, 512) +
      part(workgroups, 65535) +
      part(invocations, 256),
  )

  return {
    maxBufferSize,
    maxStorageBufferBindingSize,
    maxTextureDimension2D,
    maxTextureDimension3D,
    maxComputeWorkgroupsPerDimension: workgroups,
    maxComputeInvocationsPerWorkgroup: invocations,
    transientAttachmentSupported: features.includes('transient-attachment'),
    features: [...features].sort(),
    score,
    vendor,
    architecture,
  }
}

/**
 * 优先使用 `createRenderPipelineAsync` 避免首帧编译卡顿；
 * 老实现没有异步入口时同步降级，调用方无需维护两条分支。
 */
export async function createRenderPipelineAsync(
  device: DeviceLike,
  descriptor: unknown,
): Promise<unknown> {
  if (typeof device.createRenderPipelineAsync === 'function') {
    return device.createRenderPipelineAsync(descriptor)
  }
  return device.createRenderPipeline(descriptor)
}

/** 分片上限：按 adapter 可承诺的 storage binding 与 workgroup 计算安全 dispatch 数。 */
export function dispatchForElements(report: AdapterMemoryReport, elements: number, workgroupSize: number): number {
  if (!Number.isFinite(elements) || elements <= 0 || workgroupSize <= 0) return 0
  const perGroup = Math.max(1, Math.floor(workgroupSize))
  const needed = Math.ceil(elements / perGroup)
  const cap = report.maxComputeWorkgroupsPerDimension || 65535
  return Math.min(needed, cap)
}
