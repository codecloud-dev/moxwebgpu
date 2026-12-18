import { describe, expect, it } from 'vitest'
import { planBackend } from '../../src/gl/detect.js'

describe('pure backend planner', () => {
  it('picks WebGPU first in auto mode', () => {
    expect(planBackend('auto', { webgpu: true, webgl2Float: true })).toEqual({
      kind: 'webgpu',
      detail: 'WebGPU adapter interface present',
    })
  })

  it('falls back to WebGL2 when WebGPU is unavailable', () => {
    const result = planBackend('auto', { webgpu: false, webgl2Float: true })
    expect(result.kind).toBe('webgl2')
    expect(result.detail).toContain('fell back')
  })

  it('reports unsupported with an explicit reason when neither backend is available', () => {
    const result = planBackend('auto', { webgpu: false, webgl2Float: false })
    expect(result.kind).toBe('unsupported')
    expect(result.detail).toContain('Neither')
  })

  it('honours explicit preferences without silently downgrading', () => {
    expect(planBackend('webgpu', { webgpu: false, webgl2Float: true })).toEqual({
      kind: 'unsupported',
      detail: 'WebGPU requested but navigator.gpu is unavailable',
    })
    expect(planBackend('webgl2', { webgpu: true, webgl2Float: false })).toEqual({
      kind: 'unsupported',
      detail: 'WebGL2 requested but float render targets unavailable',
    })
  })
})
