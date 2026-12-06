/**
 * Shared controls for async GPU operations.
 *
 * WebGPU request/mapAsync promises cannot be cancelled in place, so abort and
 * timeout reject the caller promptly while the underlying request may still
 * settle. Retries re-run the whole attempt (e.g. request the adapter again).
 */

export interface AsyncOptions {
  /** Cancel the operation; an aborted operation is never retried. */
  signal?: AbortSignal;
  /** Per-attempt deadline in milliseconds (not a total deadline). */
  timeoutMs?: number;
  /** Extra attempts after the first failure. Default 0. */
  retries?: number;
  /** Fixed delay between attempts in milliseconds. Default 0. */
  retryDelayMs?: number;
}

function namedError(name: 'AbortError' | 'TimeoutError', message: string): Error {
  const err = new Error(message);
  err.name = name;
  return err;
}

function abortReason(signal: AbortSignal | undefined): unknown {
  return signal?.aborted
    ? (signal.reason ?? namedError('AbortError', 'moxwebgpu: operation aborted'))
    : namedError('AbortError', 'moxwebgpu: operation aborted');
}

function isAbortError(err: unknown): boolean {
  return typeof err === 'object' && err !== null && 'name' in err && err.name === 'AbortError';
}

function validate(options: AsyncOptions): void {
  const { timeoutMs, retries, retryDelayMs } = options;
  if (timeoutMs !== undefined && (!Number.isFinite(timeoutMs) || timeoutMs < 0)) {
    throw new TypeError('moxwebgpu: timeoutMs must be a finite non-negative number');
  }
  if (retries !== undefined && (!Number.isSafeInteger(retries) || retries < 0)) {
    throw new TypeError('moxwebgpu: retries must be a non-negative integer');
  }
  if (retryDelayMs !== undefined && (!Number.isFinite(retryDelayMs) || retryDelayMs < 0)) {
    throw new TypeError('moxwebgpu: retryDelayMs must be a finite non-negative number');
  }
}

/** Wait before the next attempt; aborting during the wait rejects immediately. */
function wait(ms: number, signal: AbortSignal | undefined): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortReason(signal));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    if (signal?.aborted) onAbort();
    else signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * Run an async attempt with abort, timeout and retry semantics.
 * A timeout is retryable; an explicit abort is not.
 */
export async function withAsyncOptions<T>(
  attempt: (index: number) => Promise<T>,
  options: AsyncOptions = {},
): Promise<T> {
  validate(options);
  const { signal, timeoutMs, retries = 0, retryDelayMs = 0 } = options;
  const total = retries + 1;
  let lastError: unknown;

  for (let i = 0; i < total; i++) {
    if (signal?.aborted) throw abortReason(signal);

    let timer: ReturnType<typeof setTimeout> | undefined;
    let rejectRace: (err: unknown) => void = () => {};
    const cancelled = new Promise<never>((_resolve, reject) => { rejectRace = reject; });
    const onAbort = () => rejectRace(abortReason(signal));
    signal?.addEventListener('abort', onAbort, { once: true });
    if (timeoutMs !== undefined) {
      timer = setTimeout(
        () => rejectRace(namedError('TimeoutError', `moxwebgpu: operation timed out after ${timeoutMs}ms`)),
        timeoutMs,
      );
    }

    try {
      return await Promise.race([attempt(i), cancelled]);
    } catch (err) {
      lastError = err;
      if (signal?.aborted) throw abortReason(signal);
      if (isAbortError(err)) throw err;
      if (i + 1 < total) await wait(retryDelayMs, signal);
    } finally {
      if (timer !== undefined) clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
    }
  }
  throw lastError;
}
