/**
 * int8 quantization helpers — zero dependencies.
 *
 * Per-tensor affine (asymmetric) quantization with float32 scale + zero point:
 *   q = clamp(round(x / scale) + zeroPoint, 0, 255)
 *   x' = (q - zeroPoint) * scale
 * Useful for storing weights compactly; dequantize back to f32 before a matmul
 * unless a future kernel adds native int8 dot products.
 */

export interface QuantizedTensor {
  shape: number[];
  scale: number;
  zeroPoint: number;
  data: Uint8Array;
}

/** Quantize a f32 array to uint8 with per-tensor scale/zero-point. */
export function quantizeInt8(values: Float32Array, shape: number[]): QuantizedTensor {
  let min = Infinity, max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    throw new Error('moxwebgpu: quantizeInt8 requires finite values');
  }
  if (min === max) {
    // Constant tensor: scale 1, zero point at 0, all values 0 (dequant = 0).
    // Use a tiny scale so dequant recovers the constant via zeroPoint trick.
    const z = Math.max(0, Math.min(255, Math.round(-min)));
    const scale = min === 0 ? 1 : 1;
    const data = new Uint8Array(values.length);
    data.fill(z);
    return { shape: [...shape], scale, zeroPoint: z, data };
  }
  const scale = (max - min) / 255;
  const zeroPoint = Math.round(-min / scale);
  const data = new Uint8Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const q = Math.round(values[i] / scale) + zeroPoint;
    data[i] = Math.max(0, Math.min(255, q));
  }
  return { shape: [...shape], scale, zeroPoint, data };
}

/** Dequantize back to f32. */
export function dequantizeInt8(q: QuantizedTensor): Float32Array {
  const out = new Float32Array(q.data.length);
  for (let i = 0; i < q.data.length; i++) {
    out[i] = (q.data[i] - q.zeroPoint) * q.scale;
  }
  return out;
}

/** Serialize a quantized tensor to a compact JSON-safe object. */
export function serializeInt8(q: QuantizedTensor): { shape: number[]; scale: number; zeroPoint: number; b64: string } {
  let s = '';
  for (let i = 0; i < q.data.length; i++) s += String.fromCharCode(q.data[i]);
  const b64 = typeof btoa === 'function' ? btoa(s) : Buffer.from(q.data).toString('base64');
  return { shape: q.shape, scale: q.scale, zeroPoint: q.zeroPoint, b64 };
}

/** Deserialize from serializeInt8 output. */
export function deserializeInt8(o: { shape: number[]; scale: number; zeroPoint: number; b64: string }): QuantizedTensor {
  const bin = typeof atob === 'function' ? atob(o.b64) : Buffer.from(o.b64, 'base64').toString('binary');
  const data = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) data[i] = bin.charCodeAt(i);
  return { shape: o.shape, scale: o.scale, zeroPoint: o.zeroPoint, data };
}
