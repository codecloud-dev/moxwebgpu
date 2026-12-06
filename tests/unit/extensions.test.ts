import { describe, it, expect } from 'vitest';
import {
  quantizeInt8, dequantizeInt8, serializeInt8, deserializeInt8,
} from '../../src/training/quantize.js';
import {
  parseSafetensors, listSafetensors, readTensor,
} from '../../src/training/safetensors.js';
import { MoxProfiler } from '../../src/core/profiler.js';
import { SGD, Adam } from '../../src/training/optimizer.js';
import { createNode, topoSort, type OpDef } from '../../src/graph/lazy.js';
import { backward } from '../../src/graph/autograd.js';

describe('int8 quantization', () => {
  it('round-trips within tolerance', () => {
    const values = new Float32Array([0, 0.5, 1, -1, 0.25, -0.75, 1, 1]);
    const q = quantizeInt8(values, [2, 4]);
    expect(q.shape).toEqual([2, 4]);
    expect(q.data.length).toBe(8);
    const back = dequantizeInt8(q);
    for (let i = 0; i < values.length; i++) {
      expect(Math.abs(back[i] - values[i])).toBeLessThan(q.scale + 1e-6);
    }
  });

  it('handles a constant tensor (round-trips to the original value)', () => {
    const q = quantizeInt8(new Float32Array([3, 3, 3]), [3]);
    expect(Number.isFinite(q.scale)).toBe(true);
    expect(q.scale).toBeGreaterThan(0);
    const back = dequantizeInt8(q);
    expect(back.length).toBe(3);
    for (const v of back) expect(v).toBeCloseTo(3, 5);
  });

  it('serializes to JSON-safe form', () => {
    const q = quantizeInt8(new Float32Array([1, 2, 3]), [3]);
    const s = serializeInt8(q);
    const back = deserializeInt8(JSON.parse(JSON.stringify(s)));
    expect(Array.from(back.data)).toEqual(Array.from(q.data));
    expect(back.scale).toBeCloseTo(q.scale);
  });
});

describe('safetensors reader', () => {
  function buildSafetensors(f32: Float32Array, shape: number[], name = 'weight'): ArrayBuffer {
    const header: any = {
      [name]: { dtype: 'F32', shape, data_offsets: [0, f32.byteLength] },
    };
    const headerJson = new TextEncoder().encode(JSON.stringify(header));
    const buf = new ArrayBuffer(8 + headerJson.length + f32.byteLength);
    const view = new DataView(buf);
    view.setUint32(0, headerJson.length, true);
    view.setUint32(4, 0, true);
    new Uint8Array(buf, 8, headerJson.length).set(headerJson);
    new Uint8Array(buf, 8 + headerJson.length).set(new Uint8Array(f32.buffer));
    return buf;
  }

  it('parses header and lists tensors', () => {
    const buf = buildSafetensors(new Float32Array([1, 2, 3, 4]), [2, 2]);
    const list = listSafetensors(buf);
    expect(list).toHaveLength(1);
    expect(list[0].name).toBe('weight');
    expect(list[0].shape).toEqual([2, 2]);
    expect(list[0].dtype).toBe('F32');
  });

  it('reads tensor data', () => {
    const buf = buildSafetensors(new Float32Array([1, 2, 3, 4]), [2, 2]);
    const arr = readTensor(buf, 'weight');
    expect(Array.from(arr)).toEqual([1, 2, 3, 4]);
  });

  it('rejects malformed header', () => {
    expect(() => parseSafetensors(new ArrayBuffer(4))).toThrow(/too short/);
  });
});

describe('MoxProfiler', () => {
  it('counts dispatches and cpu time', () => {
    const p = new MoxProfiler();
    const e1 = p.beginDispatch('add', [1, 1, 1]);
    e1();
    const e2 = p.beginDispatch('add', [2, 1, 1]);
    e2();
    p.beginDispatch('matmul')();
    const r = p.snapshot();
    expect(r.totalDispatches).toBe(3);
    expect(r.kernels.find((k) => k.label === 'add')!.dispatches).toBe(2);
    expect(r.kernels.find((k) => k.label === 'add')!.lastWorkgroups).toEqual([2, 1, 1]);
    expect(p.report()).toContain('moxwebgpu profiler');
    p.reset();
    expect(p.snapshot().totalDispatches).toBe(0);
  });

  it('disabled profiler is a no-op', () => {
    const p = new MoxProfiler();
    p.setEnabled(false);
    p.beginDispatch('x')();
    expect(p.snapshot().totalDispatches).toBe(0);
  });
});

describe('optimizer serialization', () => {
  it('SGD round-trips momentum state', () => {
    const sgd = new SGD(0.01, 0.9);
    (sgd as any).velocity = [new Float32Array([1, 2, 3])];
    const s = sgd.serialize();
    const other = new SGD(0.1);
    other.load(JSON.parse(JSON.stringify(s)));
    expect(other.lr).toBeCloseTo(0.01);
    expect(other.momentum).toBeCloseTo(0.9);
    expect(Array.from((other as any).velocity[0])).toEqual([1, 2, 3]);
  });

  it('Adam round-trips moments', () => {
    const adam = new Adam(0.001);
    (adam as any).m = [new Float32Array([0.1, 0.2])];
    (adam as any).v = [new Float32Array([0.01, 0.04])];
    (adam as any).t = 5;
    const s = adam.serialize();
    const other = new Adam(0.5);
    other.load(JSON.parse(JSON.stringify(s)));
    expect((other as any).t).toBe(5);
    const m = Array.from((other as any).m[0]) as number[];
    expect(m[0]).toBeCloseTo(0.1);
    expect(m[1]).toBeCloseTo(0.2);
  });

  it('rejects mismatched optimizer types', () => {
    expect(() => new SGD(0.1).load(new Adam(0.1).serialize())).toThrow(/cannot load/);
  });
});

describe('autograd DAG cycle detection', () => {
  const dummyDef: OpDef = {
    name: 'dummy',
    outShape: () => [1],
    build: () => ({ steps: [] }),
  };

  it('rejects a self-referential node', () => {
    // Build a node whose input is itself (illegal DAG).
    const n = createNode(dummyDef, [{ shape: [1], dtype: 'f32', node: null }], {});
    n.inputs = [n]; // inject cycle
    expect(() => backward({ node: n, ctx: {}, toFloat: () => ({ mul: () => ({ add: () => ({}) }) }) } as any))
      .toThrow(/cycle/);
  });

  it('accepts a valid DAG', () => {
    const a = createNode(dummyDef, [{ shape: [1], dtype: 'f32', node: null }], {});
    const b = createNode(dummyDef, [{ shape: [1], dtype: 'f32', node: a }], {});
    expect(topoSort(b)).toHaveLength(2);
  });

  it('rejects a cyclic graph in topoSort instead of recursing forever', () => {
    const a = createNode(dummyDef, [{ shape: [1], dtype: 'f32', node: null }], {});
    const b = createNode(dummyDef, [{ shape: [1], dtype: 'f32', node: a }], {});
    a.inputs = [b];
    expect(() => topoSort(b)).toThrow(/cycle/);
  });
});
