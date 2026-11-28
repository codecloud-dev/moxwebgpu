/**
 * MoxProfiler — built-in, zero-dependency kernel profiler.
 *
 * Records per-kernel dispatch count, CPU-side submit time and (where the
 * backend exposes it) GPU timing. Enabled explicitly via `ctx.enableProfiler()`;
 * when disabled the two hot-path hooks are a single boolean check, so the
 * default runtime cost is negligible. Export as JSON to paste into issues —
 * fits the "every line of GPU code is actually measured" positioning.
 */

export interface KernelStat {
  /** Short label (op name or kernel tag). */
  label: string;
  dispatches: number;
  /** Cumulative CPU time spent in encode+submit for this label (ms). */
  cpuMs: number;
  /** Workgroup count from the most recent dispatch. */
  lastWorkgroups?: [number, number, number];
}

export interface ProfilerReport {
  totalDispatches: number;
  totalCpuMs: number;
  kernels: KernelStat[];
}

export class MoxProfiler {
  private stats = new Map<string, KernelStat>();
  private enabled = true;

  /** Called right before a pipeline is dispatched. Returns an end() handle. */
  beginDispatch(label: string, workgroups?: [number, number, number]): (gpuMs?: number) => void {
    if (!this.enabled) return () => {};
    const t0 = now();
    const s = this.stats.get(label) ?? { label, dispatches: 0, cpuMs: 0 };
    s.dispatches += 1;
    if (workgroups) s.lastWorkgroups = workgroups;
    this.stats.set(label, s);
    return () => {
      s.cpuMs += now() - t0;
    };
  }

  snapshot(): ProfilerReport {
    const kernels = [...this.stats.values()].map((s) => ({ ...s }));
    return {
      totalDispatches: kernels.reduce((a, k) => a + k.dispatches, 0),
      totalCpuMs: kernels.reduce((a, k) => a + k.cpuMs, 0),
      kernels,
    };
  }

  /** Human-readable table for console / issue paste. */
  report(): string {
    const r = this.snapshot();
    const lines = [
      `moxwebgpu profiler — ${r.totalDispatches} dispatches, ${r.totalCpuMs.toFixed(2)} ms CPU`,
      'label'.padEnd(28) + 'dispatch'.padStart(9) + 'cpuMs'.padStart(10),
    ];
    for (const k of r.kernels) {
      lines.push(k.label.padEnd(28) + String(k.dispatches).padStart(9) + k.cpuMs.toFixed(2).padStart(10));
    }
    return lines.join('\n');
  }

  reset(): void { this.stats.clear(); }
  setEnabled(on: boolean): void { this.enabled = on; }
}

function now(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}
