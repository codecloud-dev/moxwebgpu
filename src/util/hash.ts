/**
 * 64-bit-style string id: two independent 32-bit hashes (djb2 + FNV-1a).
 *
 * Diagnostic use only. Never use a hash as a cache key: even 64 bits can
 * collide, and a collision here would silently reuse the wrong pipeline.
 * PipelineCache keys on the exact WGSL source instead.
 */
export function hashString(s: string): string {
  let djb2 = 5381;
  let fnv = 2166136261;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    djb2 = ((djb2 << 5) + djb2 + c) | 0;
    fnv = Math.imul(fnv ^ c, 16777619) | 0;
  }
  return `${(djb2 >>> 0).toString(36)}:${(fnv >>> 0).toString(36)}`;
}
