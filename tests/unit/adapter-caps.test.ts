import { describe, expect, it } from 'vitest'
import {
  TRANSIENT_ATTACHMENT_USAGE,
  createRenderPipelineAsync,
  dispatchForElements,
  probeAdapterMemory,
  withTransientAttachment,
  withoutTransientAttachment,
  type AdapterLike,
  type DeviceLike,
} from '../../src/util/adapterCaps.js'

describe('adapter capability probing', () => {
  it('reports only promised limits and keeps vendor unknown when info is absent', () => {
    const adapter: AdapterLike = {
      limits: {
        maxBufferSize: 256 * 1024 * 1024,
        maxStorageBufferBindingSize: 128 * 1024 * 1024,
        maxTextureDimension2D: 8192,
        maxTextureDimension3D: 2048,
        maxComputeWorkgroupsPerDimension: 65535,
        maxComputeInvocationsPerWorkgroup: 256,
      },
      features: new Set(['timestamp-query', 'float32-filterable']),
    }
    const report = probeAdapterMemory(adapter)
    expect(report.maxBufferSize).toBe(256 * 1024 * 1024)
    expect(report.maxStorageBufferBindingSize).toBe(128 * 1024 * 1024)
    expect(report.vendor).toBe('unknown')
    expect(report.architecture).toBe('unknown')
    expect(report.transientAttachmentSupported).toBe(false)
    expect(report.features).toEqual(['float32-filterable', 'timestamp-query'])
    expect(report.score).toBeGreaterThan(0)
  })

  it('marks transient attachment support and toggles usage bit without losing other bits', () => {
    const usage = 0x1 | 0x4
    expect(withTransientAttachment(usage)).toBe(usage | TRANSIENT_ATTACHMENT_USAGE)
    expect(withoutTransientAttachment(withTransientAttachment(usage))).toBe(usage)

    const report = probeAdapterMemory({
      limits: {},
      features: ['transient-attachment'],
      info: { vendor: 'mock', architecture: 'sw' },
    })
    expect(report.transientAttachmentSupported).toBe(true)
    expect(report.vendor).toBe('mock')
  })

  it('fallbacks to sync pipeline creation when async API is missing', async () => {
    const calls: string[] = []
    const device: DeviceLike = {
      createRenderPipeline: (d) => {
        calls.push('sync')
        return d
      },
    }
    const descriptor = { label: 'fallback' }
    await expect(createRenderPipelineAsync(device, descriptor)).resolves.toBe(descriptor)
    expect(calls).toEqual(['sync'])
  })

  it('prefers async pipeline creation when available', async () => {
    const calls: string[] = []
    const device: DeviceLike = {
      createRenderPipelineAsync: async (d) => {
        calls.push('async')
        return d
      },
      createRenderPipeline: () => {
        calls.push('sync')
        return null
      },
    }
    const descriptor = { label: 'async' }
    await expect(createRenderPipelineAsync(device, descriptor)).resolves.toBe(descriptor)
    expect(calls).toEqual(['async'])
  })

  it('clamps dispatch count to adapter workgroup limit', () => {
    const report = probeAdapterMemory({ limits: { maxComputeWorkgroupsPerDimension: 8 } })
    expect(dispatchForElements(report, 1024, 64)).toBe(8)
    expect(dispatchForElements(report, 0, 64)).toBe(0)
  })
})
