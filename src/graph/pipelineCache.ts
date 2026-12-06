/**
 * Pipeline cache: WGSL -> GPUComputePipeline, memoized by the exact source
 * text so repeated ops reuse compiled pipelines. A hash is NOT used as the
 * key: even a 64-bit hash can collide, and reusing the wrong pipeline would
 * silently compute wrong results.
 */

export class PipelineCache {
  private device: GPUDevice;
  private cache = new Map<string, Map<string, GPUComputePipeline>>();

  constructor(device: GPUDevice) {
    this.device = device;
  }

  /**
   * Get (or compile) a pipeline for the given WGSL source + entry point.
   * The cache key is derived from the source text, so identical kernels
   * share one pipeline regardless of which op instance produced them.
   */
  get(wgsl: string, entryPoint = 'main'): GPUComputePipeline {
    let byEntry = this.cache.get(wgsl);
    if (!byEntry) {
      byEntry = new Map();
      this.cache.set(wgsl, byEntry);
    }
    let pipeline = byEntry.get(entryPoint);
    if (!pipeline) {
      const module = this.device.createShaderModule({ code: wgsl });
      // WebGPU validation failures are silent by design (invalid object +
      // no-op dispatch). Surface shader compile errors loudly instead.
      module.getCompilationInfo?.().then((info) => {
        const errors = info.messages.filter((m) => m.type === 'error');
        if (errors.length > 0) {
          const detail = errors.map((m) => `  [${m.lineNum}:${m.linePos}] ${m.message}`).join('\n');
          console.error(`moxwebgpu: WGSL compile error(s):\n${detail}\n--- generated shader ---\n${wgsl}`);
        }
      }).catch(() => {});
      pipeline = this.device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint },
      });
      byEntry.set(entryPoint, pipeline);
    }
    return pipeline;
  }

  /** Number of compiled pipelines currently cached. */
  get size(): number {
    let total = 0;
    for (const byEntry of this.cache.values()) total += byEntry.size;
    return total;
  }
}
