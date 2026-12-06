/**
 * Optimizers for moxwebgpu training, with serializable state.
 *
 * State lives on CPU (plain Float32Array) and is applied to leaf Tensors via
 * `ctx.tensor(...)` + a copy into the GPU buffer. Keeping state on CPU makes
 * checkpoint save/load trivial (ArrayBuffer / JSON) and avoids holding GPU
 * buffers across devices — a checkpoint saved on one machine loads on another.
 */

import type { Tensor } from '../tensor/tensor.js';

export interface SerializedTensor {
  shape: number[];
  dtype: string;
  /** Raw little-endian f32 bytes, base64 encoded. */
  data: string;
}

export interface SerializedOptimizer {
  type: 'sgd' | 'adam';
  lr: number;
  state: Record<string, unknown>;
}

function toBase64(arr: Float32Array): string {
  if (typeof btoa === 'function') {
    const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
    let s = '';
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return btoa(s);
  }
  // Node fallback
  return Buffer.from(arr.buffer as ArrayBuffer, arr.byteOffset, arr.byteLength).toString('base64');
}

function fromBase64(b64: string): Float32Array {
  const bin = typeof atob === 'function'
    ? atob(b64)
    : Buffer.from(b64, 'base64').toString('binary');
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function numeric(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function base64List(value: unknown): string[] {
  return Array.isArray(value) && value.every((v) => typeof v === 'string') ? value as string[] : [];
}

/** Read a leaf tensor's current values back to CPU (async GPU readback). */
export async function tensorToArray(t: Tensor): Promise<Float32Array> {
  const arr = await t.toArray();
  return arr instanceof Float32Array ? arr : Float32Array.from(arr);
}

/** Build a leaf tensor on the given context from CPU f32 data. */
export function tensorFromArray(ctx: import('../core/context.js').MoxContext, data: Float32Array, shape: number[]): Tensor {
  return ctx.tensor(data, { shape, dtype: 'f32' });
}

export abstract class Optimizer {
  abstract readonly type: 'sgd' | 'adam';
  constructor(public lr: number) {}
  /** Apply one step: param -= update computed from its grad. */
  abstract step(params: Tensor[]): Promise<void>;
  abstract serialize(): SerializedOptimizer;
  abstract load(s: SerializedOptimizer): void;
}

export class SGD extends Optimizer {
  readonly type = 'sgd' as const;
  /** Optional momentum state, keyed by a caller-provided id (index in params array). */
  private velocity: Float32Array[] = [];
  constructor(lr: number, public momentum = 0) { super(lr); }

  async step(params: Tensor[]): Promise<void> {
    for (let i = 0; i < params.length; i++) {
      const p = params[i];
      if (!p.grad) continue;
      const cur = await tensorToArray(p);
      const g = await tensorToArray(p.grad);
      let v = this.velocity[i];
      if (!v || v.length !== cur.length) v = this.velocity[i] = new Float32Array(cur.length);
      for (let j = 0; j < cur.length; j++) {
        if (this.momentum > 0) {
          v[j] = this.momentum * v[j] + g[j];
          cur[j] -= this.lr * v[j];
        } else {
          cur[j] -= this.lr * g[j];
        }
      }
      const updated = tensorFromArray(p.ctx, cur, p.shape);
      p.data = updated.data;
      p.grad = null;
    }
  }

  serialize(): SerializedOptimizer {
    return {
      type: 'sgd', lr: this.lr,
      state: { momentum: this.momentum, velocity: this.velocity.map(toBase64) },
    };
  }

  load(s: SerializedOptimizer): void {
    if (s.type !== 'sgd') throw new Error(`moxwebgpu: cannot load ${s.type} state into SGD`);
    this.lr = s.lr;
    const st = s.state as { momentum?: unknown; velocity?: unknown };
    this.momentum = numeric(st.momentum, 0);
    this.velocity = base64List(st.velocity).map(fromBase64);
  }
}

export class Adam extends Optimizer {
  readonly type = 'adam' as const;
  private t = 0;
  private m: Float32Array[] = [];
  private v: Float32Array[] = [];
  constructor(
    lr: number,
    public beta1 = 0.9,
    public beta2 = 0.999,
    public eps = 1e-8,
  ) { super(lr); }

  async step(params: Tensor[]): Promise<void> {
    this.t += 1;
    for (let i = 0; i < params.length; i++) {
      const p = params[i];
      if (!p.grad) continue;
      const cur = await tensorToArray(p);
      const g = await tensorToArray(p.grad);
      if (!this.m[i] || this.m[i].length !== cur.length) {
        this.m[i] = new Float32Array(cur.length);
        this.v[i] = new Float32Array(cur.length);
      }
      const m = this.m[i], v = this.v[i];
      for (let j = 0; j < cur.length; j++) {
        m[j] = this.beta1 * m[j] + (1 - this.beta1) * g[j];
        v[j] = this.beta2 * v[j] + (1 - this.beta2) * g[j] * g[j];
        const mHat = m[j] / (1 - Math.pow(this.beta1, this.t));
        const vHat = v[j] / (1 - Math.pow(this.beta2, this.t));
        cur[j] -= this.lr * mHat / (Math.sqrt(vHat) + this.eps);
      }
      const updated = tensorFromArray(p.ctx, cur, p.shape);
      p.data = updated.data;
      p.grad = null;
    }
  }

  serialize(): SerializedOptimizer {
    return {
      type: 'adam', lr: this.lr,
      state: {
        t: this.t, beta1: this.beta1, beta2: this.beta2, eps: this.eps,
        m: this.m.map(toBase64), v: this.v.map(toBase64),
      },
    };
  }

  load(s: SerializedOptimizer): void {
    if (s.type !== 'adam') throw new Error(`moxwebgpu: cannot load ${s.type} state into Adam`);
    this.lr = s.lr;
    const st = s.state;
    this.t = numeric(st.t, 0);
    this.beta1 = numeric(st.beta1, 0.9);
    this.beta2 = numeric(st.beta2, 0.999);
    this.eps = numeric(st.eps, 1e-8);
    this.m = base64List(st.m).map(fromBase64);
    this.v = base64List(st.v).map(fromBase64);
  }
}

// ============ Checkpoint ============

export interface Checkpoint {
  version: 1;
  createdAt: string;
  /** Serialized parameter tensors. */
  params: SerializedTensor[];
  /** Serialized optimizer state (momentum / Adam moments). */
  optimizer: SerializedOptimizer;
  /** Shape list parallel to params. */
  shapes: number[][];
}

/** Save weights + optimizer state into a plain object (JSON.stringify-able). */
export async function saveCheckpoint(params: Tensor[], optimizer: Optimizer): Promise<Checkpoint> {
  const arrays = await Promise.all(params.map(tensorToArray));
  return {
    version: 1,
    createdAt: new Date().toISOString(),
    params: arrays.map((a, i) => ({ shape: params[i].shape, dtype: 'f32', data: toBase64(a) })),
    shapes: params.map((p) => p.shape),
    optimizer: optimizer.serialize(),
  };
}

/** Load weights + optimizer state from a checkpoint into existing tensors. */
export function loadCheckpoint(ckpt: Checkpoint, params: Tensor[], optimizer: Optimizer): void {
  if (ckpt.version !== 1) throw new Error(`moxwebgpu: unsupported checkpoint version ${ckpt.version}`);
  if (ckpt.params.length !== params.length) {
    throw new Error(`moxwebgpu: checkpoint has ${ckpt.params.length} tensors but ${params.length} were provided`);
  }
  for (let i = 0; i < params.length; i++) {
    const arr = fromBase64(ckpt.params[i].data);
    const updated = tensorFromArray(params[i].ctx, arr, ckpt.shapes[i]);
    params[i].data = updated.data;
  }
  optimizer.load(ckpt.optimizer);
}
