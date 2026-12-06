import { describe, it, expect } from 'vitest';
import { withAsyncOptions } from '../../src/util/asyncOptions.js';
import { MoxContext } from '../../src/core/context.js';

/** Minimal adapter/device stand-ins: init() only stores them in the context. */
function fakeAdapter(): GPUAdapter {
  return {
    requestDevice: async () => ({
      lost: new Promise<never>(() => {}),
      queue: {},
      destroy: () => {},
    }),
  } as unknown as GPUAdapter;
}

function installGpu(requestAdapter: (opts?: unknown) => Promise<GPUAdapter | null>): () => void {
  const nav = globalThis.navigator as Navigator & { gpu?: GPU };
  const previous = Object.getOwnPropertyDescriptor(nav, 'gpu');
  Object.defineProperty(nav, 'gpu', { configurable: true, value: { requestAdapter } });
  return () => {
    if (previous) Object.defineProperty(nav, 'gpu', previous);
    else delete (nav as { gpu?: unknown }).gpu;
  };
}

describe('withAsyncOptions', () => {
  it('runs once and returns the value without options', async () => {
    let calls = 0;
    const value = await withAsyncOptions(async () => { calls++; return 42; });
    expect(value).toBe(42);
    expect(calls).toBe(1);
  });

  it('rejects an already-aborted signal without calling the operation', async () => {
    const controller = new AbortController();
    controller.abort();
    let called = false;
    await expect(withAsyncOptions(async () => { called = true; return 1; }, { signal: controller.signal }))
      .rejects.toMatchObject({ name: 'AbortError' });
    expect(called).toBe(false);
  });

  it('does not retry an abort that happens during the operation', async () => {
    const controller = new AbortController();
    let calls = 0;
    const pending = withAsyncOptions(async () => {
      calls++;
      controller.abort();
      return new Promise<number>(() => {});
    }, { signal: controller.signal, retries: 3 });
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(calls).toBe(1);
  });

  it('retries after a timeout and returns a later success', async () => {
    let calls = 0;
    const value = await withAsyncOptions(async (i) => {
      calls++;
      if (i === 0) return new Promise<number>(() => {});
      return 7;
    }, { timeoutMs: 5, retries: 1 });
    expect(value).toBe(7);
    expect(calls).toBe(2);
  });

  it('throws the last error when retries are exhausted', async () => {
    let calls = 0;
    await expect(withAsyncOptions(async () => {
      calls++;
      throw new Error(`attempt ${calls}`);
    }, { retries: 2 })).rejects.toThrow('attempt 3');
    expect(calls).toBe(3);
  });

  it('stops retrying when the signal aborts between attempts', async () => {
    const controller = new AbortController();
    let calls = 0;
    await expect(withAsyncOptions(async () => {
      calls++;
      if (calls === 1) controller.abort();
      throw new Error('boom');
    }, { signal: controller.signal, retries: 3 })).rejects.toMatchObject({ name: 'AbortError' });
    expect(calls).toBe(1);
  });

  it('rejects invalid option values', async () => {
    await expect(withAsyncOptions(async () => 1, { timeoutMs: -1 })).rejects.toThrow(TypeError);
    await expect(withAsyncOptions(async () => 1, { retries: 1.5 })).rejects.toThrow(TypeError);
    await expect(withAsyncOptions(async () => 1, { retryDelayMs: NaN })).rejects.toThrow(TypeError);
  });
});

describe('mox.init async options', () => {
  it('retries requestAdapter when no adapter is returned', async () => {
    let calls = 0;
    const restore = installGpu(async () => {
      calls++;
      return calls < 3 ? null : fakeAdapter();
    });
    try {
      const ctx = await MoxContext.init({ retries: 2 });
      expect(ctx).toBeInstanceOf(MoxContext);
      expect(calls).toBe(3);
    } finally {
      restore();
    }
  });

  it('honours an aborted signal before requesting an adapter', async () => {
    let calls = 0;
    const restore = installGpu(async () => { calls++; return fakeAdapter(); });
    const controller = new AbortController();
    controller.abort();
    try {
      await expect(MoxContext.init({ signal: controller.signal })).rejects.toMatchObject({ name: 'AbortError' });
      expect(calls).toBe(0);
    } finally {
      restore();
    }
  });

  it('times out a hanging adapter request', async () => {
    const restore = installGpu(() => new Promise<GPUAdapter | null>(() => {}));
    try {
      await expect(MoxContext.init({ timeoutMs: 5 })).rejects.toMatchObject({ name: 'TimeoutError' });
    } finally {
      restore();
    }
  });
});
