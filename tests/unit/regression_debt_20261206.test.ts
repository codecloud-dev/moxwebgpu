/**
 * 2026-12-06 还债回归测试：三处已被复现/定位的真实漏洞。
 *
 * 全部在 Node 下运行，不需要 GPU：GL 部分用最小假 WebGL2 上下文验证
 * FBO 缓存与资源释放的生命周期逻辑（不验证真实像素渲染）。
 */

import { describe, it, expect } from 'vitest';
import { quantizeInt8, dequantizeInt8, serializeInt8, deserializeInt8 } from '../../src/training/quantize.js';
import { GlRuntime } from '../../src/gl/runtime.js';
import { PipelineCache } from '../../src/graph/pipelineCache.js';
import { hashString } from '../../src/util/hash.js';

/* ------------------------------------------------------------------ */
/* 1. 常数张量 round-trip                                               */
/* ------------------------------------------------------------------ */
describe('quantizeInt8: constant tensors round-trip', () => {
  function checkConstant(c: number, n = 3) {
    const q = quantizeInt8(new Float32Array(n).fill(c), [n]);
    expect(Number.isFinite(q.scale)).toBe(true);
    expect(q.scale).toBeGreaterThan(0); // 不能为 0，否则 dequant 全丢
    const back = dequantizeInt8(q);
    expect(back.length).toBe(n);
    for (const v of back) {
      // f32 量化精度内回到原常数；非零常数绝不能变成 0。
      expect(Math.abs(v - c)).toBeLessThanOrEqual(Math.abs(c) * 1e-6 + 1e-6);
      if (c !== 0) expect(v).not.toBe(0);
    }
    return q;
  }

  it('preserves positive, negative and zero constants', () => {
    checkConstant(3);
    checkConstant(-3.5);
    checkConstant(0.75, 5);
    checkConstant(-0.75, 5);
    checkConstant(0);
  });

  it('handles f32 extremes without a zero/degenerate scale', () => {
    checkConstant(1e-30);
    checkConstant(1e30, 2);
  });

  it('survives serialize/deserialize', () => {
    const q = checkConstant(-7.25, 4);
    const restored = deserializeInt8(JSON.parse(JSON.stringify(serializeInt8(q))));
    for (const v of dequantizeInt8(restored)) expect(v).toBeCloseTo(-7.25, 5);
  });
});

/* ------------------------------------------------------------------ */
/* 2. GL 纹理 / FBO 缓存与释放                                          */
/* ------------------------------------------------------------------ */
describe('GlRuntime: one FBO per texture, all GL objects released', () => {
  function fakeGl() {
    const events: string[] = [];
    const counts: Record<string, number> = {};
    const count = (k: string) => { counts[k] = (counts[k] ?? 0) + 1; };
    let id = 0;
    let code = 0x1000;
    const consts: Record<string, number> = {};
    const base: any = {
      getExtension: (name: string) => (name === 'EXT_color_buffer_float' ? {} : null),
      getParameter: () => 4096,
      createShader: () => ({ id: ++id }),
      shaderSource: () => {},
      compileShader: () => {},
      getShaderParameter: () => true,
      getShaderInfoLog: () => '',
      deleteShader: () => count('deleteShader'),
      createProgram: () => ({ id: ++id }),
      attachShader: () => {},
      linkProgram: () => {},
      getProgramParameter: () => true,
      getProgramInfoLog: () => '',
      deleteProgram: () => count('deleteProgram'),
      createBuffer: () => ({ id: ++id }),
      bindBuffer: () => {},
      bufferData: () => {},
      deleteBuffer: () => count('deleteBuffer'),
      createTexture: () => { count('createTexture'); events.push('createTexture'); return { id: ++id }; },
      bindTexture: (_t: any, tex: any) => events.push(tex ? 'bindTexture' : 'unbindTexture'),
      texParameteri: () => {},
      texImage2D: () => {},
      texSubImage2D: () => {},
      deleteTexture: () => { count('deleteTexture'); events.push('deleteTexture'); },
      createFramebuffer: () => { count('createFramebuffer'); events.push('createFramebuffer'); return { id: ++id }; },
      bindFramebuffer: (_t: any, fb: any) => events.push(fb ? 'bindFramebuffer' : 'unbindFramebuffer'),
      framebufferTexture2D: () => {},
      checkFramebufferStatus: () => gl.FRAMEBUFFER_COMPLETE,
      deleteFramebuffer: () => { count('deleteFramebuffer'); events.push('deleteFramebuffer'); },
      useProgram: () => {},
      getAttribLocation: () => 0,
      getUniformLocation: () => null,
      enableVertexAttribArray: () => {},
      vertexAttribPointer: () => {},
      viewport: () => {},
      activeTexture: () => {},
      uniform1i: () => {},
      drawArrays: () => {},
      readPixels: () => {},
    };
    const gl: any = new Proxy(base, {
      get(target, prop: string) {
        if (prop in target) return target[prop];
        if (/^[A-Z][A-Z0-9_]*$/.test(prop)) {
          if (!(prop in consts)) consts[prop] = code++;
          return consts[prop];
        }
        return undefined;
      },
    });
    return { gl, events, counts };
  }

  it('reuses each texture FBO across passes and readbacks', () => {
    const { gl, counts } = fakeGl();
    const rt = new GlRuntime({ getContext: () => gl } as any);
    const a = rt.upload([1, 2, 3, 4]);
    const b = rt.unary(a, (v) => `(${v} * 2.0)`);
    const c = rt.binary(b, a, '+');
    rt.readback(c);
    rt.readback(c);
    rt.readback(a);
    rt.reduceSum(a);
    rt.reduceSum(a);
    // 5 个不同纹理（含两次 reduceSum 的输出），每个恰好 1 个 FBO。
    expect(counts.createTexture).toBe(5);
    expect(counts.createFramebuffer).toBe(5);
    for (let i = 0; i < 10; i++) rt.readback(c);
    expect(counts.createFramebuffer).toBe(5); // 重复读取不再新建
    rt.destroy();
  });

  it('deleteTexture/deleteFramebuffer are called on destroy, after unbinding', () => {
    const { gl, events, counts } = fakeGl();
    const rt = new GlRuntime({ getContext: () => gl } as any);
    const a = rt.upload([1, 2]);
    rt.readback(a);
    rt.destroy();
    expect(counts.deleteTexture).toBe(counts.createTexture);
    expect(counts.deleteFramebuffer).toBe(counts.createFramebuffer);
    expect(counts.deleteTexture).toBeGreaterThan(0);
    expect(counts.deleteFramebuffer).toBeGreaterThan(0);
    expect(events.indexOf('unbindFramebuffer')).toBeGreaterThan(-1);
    expect(events.indexOf('unbindFramebuffer')).toBeLessThan(events.indexOf('deleteFramebuffer'));
    expect(events.indexOf('unbindTexture')).toBeLessThan(events.indexOf('deleteTexture'));
    // destroy 是幂等的：再调一次不会重复删除。
    rt.destroy();
    expect(counts.deleteTexture).toBe(counts.createTexture);
    expect(counts.deleteFramebuffer).toBe(counts.createFramebuffer);
  });
});

/* ------------------------------------------------------------------ */
/* 3. WGSL / pipeline cache key 不碰撞                                  */
/* ------------------------------------------------------------------ */
describe('PipelineCache keys on exact WGSL, not a 32-bit hash', () => {
  // 旧 32 位 djb2 对这两个字符串都得到 'wvji3y'（后缀相同，碰撞点后保持一致）。
  const shaderA = '@compute fn main() { let x = aaar; }';
  const shaderB = '@compute fn main() { let x = aac0; }';

  function fakeDevice() {
    const compiled: string[] = [];
    const device: any = {
      createShaderModule: ({ code }: { code: string }) => {
        compiled.push(code);
        return { getCompilationInfo: async () => ({ messages: [] }) };
      },
      createComputePipeline: ({ compute }: any) => ({ entry: compute.entryPoint, id: compiled.length }),
    };
    return { device, compiled };
  }

  it('the 64-bit diagnostic hash separates an old djb2 collision pair', () => {
    expect(hashString(shaderA)).not.toBe(hashString(shaderB));
    expect(hashString(shaderA)).toContain(':'); // 两段 32 位
  });

  it('two different shaders never share a pipeline', () => {
    const { device, compiled } = fakeDevice();
    const cache = new PipelineCache(device);
    const pA = cache.get(shaderA);
    const pB = cache.get(shaderB);
    expect(pA).not.toBe(pB);
    expect(cache.size).toBe(2);
    expect(compiled).toEqual([shaderA, shaderB]);

    expect(cache.get(shaderA)).toBe(pA); // 同一 shader 仍复用
    expect(cache.get(shaderA, 'other')).not.toBe(pA); // entryPoint 也是 key 的一部分
    expect(cache.size).toBe(3);
    expect(compiled.length).toBe(3);
  });
});
