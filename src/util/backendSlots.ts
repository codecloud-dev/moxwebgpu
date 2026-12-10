/**
 * 可替换后端插槽：官方 WebGPU / WebGL2 实现只是默认 bundle，
 * 第三方推理后端可用同名插槽覆盖；撤销后按逆序恢复。
 *
 * 这与 moxsh-terminal 的 MFP v1 Bundle 模型一致：除官方市场信任锚外，
 * 官方功能也是普通实现，不享有不可替换特权。
 */

export const OFFICIAL_BUNDLE_OWNER = 'bundle.official';
export const OFFICIAL_MARKET_ID = 'market.official';

export interface BackendSlot<T> {
  slot: string;
  owner: string;
  backend: T;
}

interface OverrideRecord<T> {
  owner: string;
  slot: string;
  previous?: BackendSlot<T>;
}

/** 唯一保留的插槽是官方市场本体；kernel.* 等默认能力都可替换。 */
export function isReservedBackendSlot(slot: string): boolean {
  return slot.split(/[:/]/).includes(OFFICIAL_MARKET_ID);
}

export class BackendSlots<T> {
  private readonly active = new Map<string, BackendSlot<T>>();
  private readonly history: Array<OverrideRecord<T>> = [];
  readonly audit: string[] = [];

  /** 登记官方默认后端；与第三方使用同一张插槽表。 */
  registerDefault(slot: string, backend: T, owner = OFFICIAL_BUNDLE_OWNER): BackendSlot<T> {
    const entry: BackendSlot<T> = { slot, owner, backend };
    this.active.set(slot, entry);
    this.audit.push(`default:${owner}:${slot}`);
    return entry;
  }

  resolve(slot: string): T | undefined {
    return this.active.get(slot)?.backend;
  }

  ownerOf(slot: string): string | undefined {
    return this.active.get(slot)?.owner;
  }

  /** 覆盖后端；返回被替换的条目，方便调用方做资源交接。 */
  provide(slot: string, owner: string, backend: T): BackendSlot<T> | undefined {
    if (isReservedBackendSlot(slot)) {
      throw new TypeError(`moxwebgpu: reserved backend slot cannot be replaced: ${slot}`);
    }
    if (owner === OFFICIAL_MARKET_ID) {
      throw new TypeError(`moxwebgpu: trust anchor cannot provide third-party backend: ${owner}`);
    }
    const previous = this.active.get(slot);
    this.active.set(slot, { slot, owner, backend });
    this.history.push({ owner, slot, previous });
    this.audit.push(`provide:${owner}:${slot}`);
    return previous;
  }

  /** 撤销 owner 的全部覆盖，严格后入先出恢复。 */
  revoke(owner: string): string[] {
    const restored: string[] = [];
    for (let i = this.history.length - 1; i >= 0; i -= 1) {
      const record = this.history[i];
      if (record.owner !== owner) continue;
      this.history.splice(i, 1);
      if (record.previous) this.active.set(record.slot, record.previous);
      else this.active.delete(record.slot);
      restored.push(record.slot);
      this.audit.push(`revoke:${owner}:${record.slot}`);
    }
    return restored;
  }

  list(): Array<BackendSlot<T>> {
    return [...this.active.values()].map((entry) => ({ ...entry }));
  }
}
