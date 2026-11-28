/**
 * Minimal safetensors reader — zero dependencies.
 *
 * Format: [u64 LE headerLen][header JSON][tensor data]
 * Header maps name -> { dtype, shape, data_offsets: [start, end] }.
 * We materialize each requested tensor as a leaf on a MoxContext, so weights
 * can be loaded straight into GPU memory for forward passes. Supports the
 * common dtypes (F32/F16/I32/I64) with F16 -> F32 conversion on CPU.
 */

import type { MoxContext } from '../core/context.js';
import type { Tensor } from '../tensor/tensor.js';

interface SafetensorEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

export interface SafetensorsHeader {
  [name: string]: SafetensorEntry;
}

export function parseSafetensors(buffer: ArrayBuffer): { header: SafetensorsHeader; data: Uint8Array } {
  const view = new DataView(buffer);
  if (buffer.byteLength < 8) throw new Error('moxwebgpu: safetensors too short');
  // u64 LE — JS only needs the low 32 bits for realistic header sizes.
  const headerLen = view.getUint32(0, true);
  const hi = view.getUint32(4, true);
  if (hi !== 0) throw new Error('moxwebgpu: safetensors header > 4GB unsupported');
  const headerStart = 8;
  const headerEnd = headerStart + headerLen;
  if (headerEnd > buffer.byteLength) throw new Error('moxwebgpu: safetensors header length out of range');
  const json = new TextDecoder().decode(new Uint8Array(buffer, headerStart, headerLen));
  let header: SafetensorsHeader;
  try { header = JSON.parse(json); } catch {
    throw new Error('moxwebgpu: safetensors header is not valid JSON');
  }
  const data = new Uint8Array(buffer, headerEnd);
  return { header, data };
}

/** List tensor names + metadata without loading data. */
export function listSafetensors(buffer: ArrayBuffer): { name: string; dtype: string; shape: number[] }[] {
  const { header } = parseSafetensors(buffer);
  return Object.entries(header)
    .filter(([name]) => name !== '__metadata__')
    .map(([name, e]) => ({ name, dtype: e.dtype, shape: e.shape }));
}

function halfToFloat(h: number): number {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

/** Read one tensor into a CPU Float32Array. */
export function readTensor(buffer: ArrayBuffer, name: string): Float32Array {
  const { header, data } = parseSafetensors(buffer);
  const e = header[name];
  if (!e) throw new Error(`moxwebgpu: safetensors has no tensor "${name}"`);
  const [start, end] = e.data_offsets;
  const slice = data.subarray(start, end);
  const n = e.shape.reduce((a, b) => a * b, 1);
  switch (e.dtype) {
    case 'F32': {
      // Do not alias the source buffer: safetensors header length is not
      // guaranteed 4-byte aligned, and a Float32Array view requires alignment.
      // Copy into a fresh, aligned buffer instead.
      const view = new DataView(slice.buffer, slice.byteOffset, slice.byteLength);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = view.getFloat32(i * 4, true);
      return out;
    }
    case 'F16': {
      const view = new DataView(slice.buffer, slice.byteOffset, slice.byteLength);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = halfToFloat(view.getUint16(i * 2, true));
      return out;
    }
    case 'I32': {
      const view = new DataView(slice.buffer, slice.byteOffset, slice.byteLength);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = view.getInt32(i * 4, true);
      return out;
    }
    case 'I64': {
      const view = new DataView(slice.buffer, slice.byteOffset, slice.byteLength);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = Number(view.getBigInt64(i * 8, true));
      return out;
    }
    default: throw new Error(`moxwebgpu: unsupported safetensors dtype ${e.dtype}`);
  }
}

/** Load a tensor straight into GPU memory as a leaf. */
export function loadTensor(ctx: MoxContext, buffer: ArrayBuffer, name: string): Tensor {
  const { header } = parseSafetensors(buffer);
  const e = header[name];
  const arr = readTensor(buffer, name);
  return ctx.tensor(arr, { shape: e.shape, dtype: 'f32' });
}

/** Load several tensors, returning a name -> Tensor map. */
export function loadAll(ctx: MoxContext, buffer: ArrayBuffer, names?: string[]): Record<string, Tensor> {
  const all = listSafetensors(buffer).map((t) => t.name);
  const out: Record<string, Tensor> = {};
  for (const name of names ?? all) out[name] = loadTensor(ctx, buffer, name);
  return out;
}
