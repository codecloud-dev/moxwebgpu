# 端侧 WebGPU 推理加速与 mox-llm-studio 协同

> 面向把 moxwebgpu 用作浏览器 / 端侧推理算力底座的开发者。本文说明如何用 moxwebgpu 做 WebGPU 推理加速、与 mox-llm-studio 的 GPU 后端如何分工协同、CPU / GPU 各干什么。
>
> 对应源码：`src/index.ts`、`docs/ARCHITECTURE.md`。

## 1. 定位：moxwebgpu 是算力底座，不是模型运行时

moxwebgpu 提供**张量 + 算子 + 后端**三层能力：惰性链式张量（高层）、原始 WGSL kernel（低层）、可替换后端插槽。它本身不做分词 / 采样 / KV cache 这些模型级逻辑——那是 mox-llm-studio 的职责。两者关系：

```text
mox-llm-studio（模型运行时：分词 / 采样 / KV cache / 会话）
        │ 通过 BackendSlots 的 inference-backend:* 插槽调用
        ▼
moxwebgpu（算力底座：matmul / softmax / 量化 / 权重加载 / 后端决策）
        │
        ▼
GPU（WebGPU 主路径）或 WebGL2（回退）或 CPU（兜底）
```

## 2. 一次端侧推理的算力路径

```ts
const gpu = await mox.init();                       // 选后端、建 device/queue/pool
await loadAll(safetensorsBytes, gpu);               // 权重进 GPU buffer
const logits = await gpu.tensor(input)
  .matmul(weights)                                   // 惰性建图
  .add(bias).softmax()
  .toArray();                                        // 触发执行 + 读回
```

关键机制（见 `ARCHITECTURE.md`）：

- **惰性建图**：`createNode()` 在建图期就做形状推导，形状错误当场抛，不等到 GPU 执行。
- **拓扑执行 + 引用计数回收**：`Scheduler.materialize()` 按后序 DFS 执行，中间结果 `consumers` 归零即回池；`materialize()` 幂等，已有 buffer 直接返回。
- **matmul**：经典 16×16 分块，越界 tile 补零，非 16 倍数维度天然正确。
- **归约 / softmax**：两阶段树形归约（phase1 部分和 → phase2 折叠），softmax 按最后一轴一个 workgroup 一行。
- **稳定管线**：`OpDef` 是纯元数据，`(op, attrs)` 相同即共享 pipeline；`PipelineCache` 以 `hash(wgsl + entryPoint)` 为 key，一个 session 里同类 shader 通常只编译一次。

这对端侧的意义：**首次编译有成本，之后稳态零开销**——适合「模型常驻、多次生成」的终端会话。

## 3. CPU / GPU 分工

| 环节 | 归谁 | 原因 |
| ---- | ---- | ---- |
| 分词 / prompt 拼装 / 采样 / 停止条件 | **CPU**（JS） | 控制流密集、分支多，GPU 不擅长 |
| matmul / attention 分数 / softmax / 归约 | **GPU**（WebGPU） | 数据并行，吞吐远高于 CPU |
| 权重加载与格式解析 | **CPU 解析 → GPU 驻留** | `parseSafetensors` / `listSafetensors` / `readTensor` 在 CPU 解析头与张量，`loadTensor` / `loadAll` 上传后常驻 GPU |
| 量化 / 反量化 | **CPU 编码，GPU 计算** | `quantizeInt8` / `serializeInt8` / `deserializeInt8` 减小权重体积与带宽；`dequantizeInt8` 后走 GPU f32 算子 |
| 后端探测 / 决策 | **CPU** | `detectBackend()` / `planBackend()` 纯函数，按 `auto` / `webgpu` / `webgl2` 选路 |
| 性能归因 | **CPU 收集** | `MoxProfiler` 汇总每个 kernel 的耗时与报告 |

端侧策略：把**大模型权重下载与量化放在 CPU / 网络空闲期**，推理时权重已在 GPU buffer，热路径只做 matmul + softmax。

## 4. 与 mox-llm-studio 的 GPU 后端协同

协同点是 `src/util/backendSlots.ts` 的**可替换后端插槽（MFP v1 bundle 模型）**：

- 官方 WebGPU / WebGL2 后端作为 `bundle.official` 默认实现进入同一插槽表；
- mox-llm-studio 可用 `provide()` 覆盖 `inference-backend:*` 插槽，注入针对自己模型优化的算子实现（如融合 attention、定制 KV cache kernel）；
- `revoke(owner)` 后入先出恢复；`resolve()` / `ownerOf()` 让上层只认插槽 key，不关心背后是谁；
- **唯一不可替换的是 `market.official` 市场信任锚**——防止第三方冒充官方市场投递恶意算子。

这样 mox-llm-studio 既能用 moxwebgpu 的默认算子快速跑通，又能在热点算子上替换为自己的高性能实现，而不破坏 mox-id 的插件市场信任链。

## 5. 后端决策与端侧降级

`planBackend()` / `BackendCapabilities` 把选路策略从 DOM 探测中剥离成纯函数：

- `auto`：探测后按优先级选 WebGPU → WebGL2；
- `webgpu` / `webgl2`：显式偏好，**不降级**（失败就明确报错，不静默换后端）；
- 无可用后端时给出明确原因，而不是产出全 0 的静默结果。

WebGPU 不可用时，`detectBackend()` 惰性探测后走 WebGL2 回退（`GlRuntime` / `GlTensor` / `layout`），同一套张量风格 API 不改调用方代码。这是端侧覆盖老旧机型的关键。

`probeAdapterMemory()` 汇总 WebGPU `limits` / `features` 与可选 adapter info 给出保守相对容量评分——浏览器没有公开「总显存」API，工具**不编造该数字**，端侧据此决定能加载多大模型 / 用多少 KV cache。

## 6. 端侧工程要点

- **异步控制**：`mox.init()` / `Kernel.run()` / `Tensor.toArray()` 等支持 `signal` / `timeoutMs` / `retries` / `retryDelayMs`。超时按单次尝试计时，超时可重试，显式取消不重试；重试会重新请求 adapter 或重新派发内核，避免读到旧结果。端侧网络 / GPU 不稳定时务必设置。
- **零依赖、小体积**：运行时零 npm 依赖（`@webgpu/types` 仅类型），浏览器 IIFE 构建约 30 KB，适合端侧打包。
- **内存安全**：storage / uniform 严格分池（混池曾导致静默 no-op），staging buffer 读回即毁；`MoxProfiler` 可观测 kernel 耗时，便于端侧定位性能瓶颈。
- **安全上下文**：`navigator.gpu` 只在 https / localhost 暴露；端侧 WebView 需确认安全上下文，否则自动走 WebGL2 回退。

## 7. 隐私与国内可用性

端侧推理的价值在于**数据不出设备**：prompt、文档、图片在本地 GPU 计算，不上传服务端。moxwebgpu 是纯算力库，不发起任何网络请求——是否联网完全由上层（如 mox-llm-studio 的模型下载）决定。配合国内可用的模型分发与 mox-id 的本地身份，可构建「端侧加密、离线可跑、隐私可控」的 AI 终端。

> 一句话：moxwebgpu 管「算得快、算得稳、可降级」，mox-llm-studio 管「模型逻辑」；两者通过 `inference-backend:*` 插槽解耦，CPU 做控制流、GPU 做数据并行，端侧即可获得可观的推理加速。
