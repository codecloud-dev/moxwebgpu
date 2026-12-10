import { describe, it, expect } from 'vitest';
import {
  BackendSlots,
  isReservedBackendSlot,
  OFFICIAL_BUNDLE_OWNER,
} from '../../src/util/backendSlots.js';

describe('BackendSlots: 官方默认后端可替换并可逆', () => {
  it('第三方覆盖后禁用，按逆序恢复官方实现', () => {
    const slots = new BackendSlots<string>();
    slots.registerDefault('inference-backend:webgpu', 'official-webgpu');
    slots.registerDefault('inference-backend:webgl2', 'official-webgl2');

    expect(slots.resolve('inference-backend:webgpu')).toBe('official-webgpu');
    expect(slots.ownerOf('inference-backend:webgpu')).toBe(OFFICIAL_BUNDLE_OWNER);

    const prev = slots.provide('inference-backend:webgpu', 'plugin.wasm', 'wasm-webgpu');
    expect(prev?.owner).toBe(OFFICIAL_BUNDLE_OWNER);
    expect(slots.resolve('inference-backend:webgpu')).toBe('wasm-webgpu');

    expect(slots.revoke('plugin.wasm')).toEqual(['inference-backend:webgpu']);
    expect(slots.resolve('inference-backend:webgpu')).toBe('official-webgpu');
    expect(slots.resolve('inference-backend:webgl2')).toBe('official-webgl2');
  });

  it('多重覆盖按 LIFO 恢复', () => {
    const slots = new BackendSlots<number>();
    slots.registerDefault('kernel.renderer', 1);
    slots.provide('kernel.renderer', 'a', 2);
    slots.provide('kernel.renderer', 'b', 3);
    expect(slots.resolve('kernel.renderer')).toBe(3);
    expect(slots.revoke('b')).toEqual(['kernel.renderer']);
    expect(slots.resolve('kernel.renderer')).toBe(2);
    expect(slots.revoke('a')).toEqual(['kernel.renderer']);
    expect(slots.resolve('kernel.renderer')).toBe(1);
  });

  it('官方市场信任锚不可替换', () => {
    expect(isReservedBackendSlot('provider:market.official')).toBe(true);
    expect(isReservedBackendSlot('kernel.renderer')).toBe(false);
    const slots = new BackendSlots<string>();
    slots.registerDefault('provider:market.official', 'official-market', 'market.official');
    expect(() => slots.provide('provider:market.official', 'plugin.evil', 'fake')).toThrow(/reserved/);
    expect(slots.resolve('provider:market.official')).toBe('official-market');
  });
});
