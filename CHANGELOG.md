# Changelog

本项目所有显著变更都记录在此文件中。

格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/),
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [1.3.3.0001] - 2026-12-20

### 新增

- **端侧 WebGPU 推理协同指南**：新增 `docs/edge-inference.md`，说明用 moxwebgpu 做浏览器 / 端侧推理加速的路径（惰性张量、matmul、int8 量化、safetensors 权重加载）、CPU/GPU 分工、通过 `inference-backend:*` 可替换后端插槽与 mox-llm-studio 协同、WebGL2 回退与端侧异步控制要点。

## [1.3.3] - 2026-12-18

### 变更

- **后端决策纯函数化**：新增公开 `planBackend()` 与 `BackendCapabilities`，把 `auto` / `webgpu` / `webgl2` 三档选择、显式偏好不降级、无可用后端时给出明确原因等策略从 DOM 探测中剥离。`detectBackend()` 改为惰性探测后调用纯函数，保持「偏好 WebGPU 时不创建 WebGL2 上下文」的性能与副作用约束。
- 新增 `tests/unit/backend-plan.test.ts`，覆盖优先级、回退、显式偏好不降级与失败原因文本。

## [1.3.2] - 2026-12-12

### 新增

- **Adapter 能力探测**：`probeAdapterMemory()` 汇总 WebGPU `limits` / `features` 与可选的 adapter info，给出保守的相对容量评分；浏览器没有公开「总显存」API，工具不编造该数字。
- **异步渲染管线**：`createRenderPipelineAsync()` 优先走 `createRenderPipelineAsync`，老运行时自动回退同步创建，避免调用方维护两套分支。
- **Transient attachment 辅助**：`withTransientAttachment()` / `withoutTransientAttachment()` 显式管理 `GPUTextureUsage.TRANSIENT_ATTACHMENT`，`dispatchForElements()` 按 adapter workgroup 上限收敛 dispatch 数。
- 新增 `tests/unit/adapter-caps.test.ts`，覆盖能力解析、feature 位、同步/异步回退与 dispatch 钳制。

## [1.3.1] - 2026-12-10

### 新增

- **`BackendSlots` 可替换后端插槽**：官方 WebGPU / WebGL2 后端作为 `bundle.official` 默认实现进入同一插槽表，第三方可用 `provide()` 覆盖 `inference-backend:*` / `kernel.*` 插槽，`revoke(owner)` 后入先出恢复；`resolve()` / `ownerOf()` 供上层只认插槽 key。唯一不可替换的是 `market.official` 市场信任锚。
- 新增 `tests/unit/backend-slots.test.ts` 覆盖官方实现替换、多重覆盖逆序恢复与信任锚拒绝。

## [1.3.0] - 2026-12-06（待发布）

### 新增

- **异步控制**：`mox.init()` / `MoxContext.reinitialize()` 与 `Kernel.run()` / `Scheduler.readback()` / `Tensor.toArray()` / `Tensor.item()` 接受 `signal`、`timeoutMs`、`retries`、`retryDelayMs`。超时按单次尝试计时，超时可重试，显式取消不重试；重试会重新请求 adapter 或重新派发内核，避免读到旧结果。
- **类型收紧**：公开 `OpDef` / `BackwardFn` 的 `attrs` 改为 `unknown` 值字典并配类型守卫；`createNode` 输入改为结构化张量源，去掉内部 `any`；TypedArray 视图统一走 `viewTypedArray()`。
- **环检测补齐**：`topoSort()` 现在与 autograd 的反向图遍历一样显式拒绝环图并报错，避免调度阶段无限递归。

### 变更

- 发布工作流默认启用：推 `v*` tag 即通过 OIDC provenance 发布；仅当仓库变量 `DISABLE_NPM_PUBLISH=true` 时停发。
- 同步中英文 README 的版本号、测试数量与状态表。

### 修复

- **量化常数张量**：`quantizeInt8` 在 `min===max` 时使用退化 scale，导致任意非零常数反量化后变成 0；现按 uint8 全区间映射到端点（`zeroPoint` 取另一端），保证常数 round-trip 正确且 scale 恒大于 0。
- **WebGL2 资源泄漏**：`GlRuntime` 每次运算/readback 都新建 FBO 且从不释放纹理；现按纹理缓存 FBO 复用，并在 `destroy()` 中解绑后删除全部 texture/framebuffer。
- **pipeline 缓存碰撞**：`PipelineCache` 不再用 32 位 djb2 哈希当 key，改为按精确 WGSL 源文本 + entryPoint 索引；`hashString` 升级为 64 位诊断 id，仅作诊断用途。

### 验证

- `pnpm exec tsc --noEmit`、`pnpm build`、`pnpm test`（104 单元）、`pnpm test:gpu`（43 端到端，含 6 WebGL2）、`pnpm test:gl2`（6）均真实通过。
- WebGL2 回退与 `numElements()` 非法维度校验回归通过，未重复实现。

## [1.2.1] - 2026-12-03

### 修复

- **形状维度校验**：`numElements()` 此前对负数、小数、`NaN`、`Infinity` 等非法维度静默算出错误元素个数，可能带进 uniform 与缓冲区分配；现显式报错。codegen 内重复的等价实现改为复用同一函数。
- **类型检查**：`tsconfig.lib` 补 `ES2021`（`FinalizationRegistry` 所需），`finalizerToken` 类型由错误的 `{ unregister(): void }` 改为 `object`；修复 CI `tsc --noEmit` 既有失败，测试仍 84 通过。

## [1.2.0] - 2026-11-22

### 新增

- **WebGL2 回退后端**：无 WebGPU 时可用 `GlRuntime` + `GlTensor` 跑同一套张量风格 API（add/sub/mul/div、exp/sqrt/relu/sigmoid、matmul、sum/mean、row/col 广播）。浮点纹理 + fragment shader 执行，`detectBackend()` 三态探测（webgpu/webgl2/unsupported），`hasWebGl2()` 单独判浮点渲染能力。
- 新增 `pnpm test:gl2`，在 SwiftShader 的真实 WebGL2 上下文里做数值回归；matmul、广播、reduce 均对照 JS 参考值验证。

### 说明

- WebGL2 无 compute shader，reduce/matmul 在单 fragment 内循环实现，大张量上比 WebGPU compute pass 慢，属预期取舍；需要自写 WGSL kernel 的高级能力仍走 WebGPU 路径。

## [1.1.6] - 2026-11-21

### 变更

- 发布工作流用 `id-token: write` + `pnpm publish --provenance --access public` 签发 OIDC provenance；仅发布链路变更，包功能无变化。

## [1.1.5] - 2026-11-21

### 修复

- **`slice()` 在算子层也守门**：链式 API 与 `apply(sliceDef, ...)` 两条路径都会拒绝非整数 start/size 与越界范围，避免非法坐标变成 WGSL uniform 里的 NaN/越界读取。
- 英文 README 的 FUNDING 链接修到本仓，不再指向旧仓库。
## [1.1.4] - 2026-11-19

直接真跑 GPU 数值梯度测试，抓出三个会让训练结果静默错误的真 bug，并修掉一个会让 GPU 测试拿旧构建产物验证的假绿通道。

### 修复

- **ReLU 梯度用错对象**：旧实现用 `sign(relu(x))` 判定导数，而 `relu(x) >= 0`，整个负半轴都拿到 `0.5` 的虚假梯度；死 ReLU 本该完全不更新。改为用输入 `sign(x)`，并由 GPU 数值梯度测试钉死。
- **广播轴 `sumTo` 选错轴**：旧启发式比较首维，遇到 `[2,2] * [2]` 这类方形张量会把行广播误判成列广播，梯度 reduce 到错误的轴（真跑出现 3 vs 4 的偏差）。改为与 `broadcastMode` 一致的尾部对齐规则：目标尾维等于当前尾维 → 行广播，sum 掉首轴；否则 sum 掉尾轴。
- **`pow` 完全没有注册反向传播**：`powDef` / `powScalarDef` 只存在前向算子，`backward()` 遇到幂运算会静默产出 `null`，训练 containing power term 的 loss 会整段丢梯度。补上 `x^y` 双操作数梯度 `g·y·x^(y-1)` / `g·x^y·ln(x)` 与标量指数梯度 `g·c·x^(c-1)`，并加两个 GPU 数值梯度回归。
- **GPU 测试假绿通道**：`test:gpu` 直接加载 `dist/moxwebgpu.browser.js`，但不先构建；源码修完后旧 bundle 仍在被验证。现把 `test:gpu` 改成先 `pnpm build` 再跑浏览器测试，避免拿过期产物当真绿/真红。

### 验证

- `pnpm exec tsc --noEmit` EXIT=0。
- `pnpm test` EXIT=0：3 文件 / **66 单元测试**全过。
- `pnpm test:gpu` EXIT=0：先真构建（ESM/CJS/IIFE/DTS），再在 SwiftShader Vulkan 上跑 5 文件 / **37 GPU 端到端测试**全过，包含新增 pow 数值梯度回归。
- `pnpm bench` EXIT=0（真实 GPU dispatch + readback，SwiftShader 软件渲染，数值随机器负载波动）：add 1M f32 **67.80 ms**；matmul 512×512 **597.70 ms（0.45 GFLOP/s）**；sum 1M f32 **35.30 ms**；add→relu→mul→sum 1M **199.10 ms**。
- `dist/index.js` 中 `MOXWEBGPU_VERSION` 由构建期注入为 `1.1.4`。

## [1.1.3] - 2026-11-14

### 升级依赖

- 升级 devDependencies 到最新兼容版（不升破坏性 MAJOR）：
  - `vitest` 3.2.7 → 4.1.12（修复 tinypool 原型污染 RCE 与 @vitest/mocker 路径穿越等 critical / moderate 漏洞）
  - `tsup` 8.5.1 → 9.0.0（构建链路，已验证产物一致）
  - `@types/node` 22.20.5 → 26.6.6（类型定义，仅 dev）
- 保留 `pnpm.overrides` 不变：`vite` 锁 `>=7.3.7 <8`、`esbuild` 钉 `0.28.2`（仍为各自最新，已无已知漏洞）。
- `pnpm audit` 由 5 个漏洞（2 critical / 3 moderate）降为 0。
- `typescript`（5.x 最新）、`playwright-core` 已是最新兼容版，未改动。
- `pnpm build` 与 `pnpm test`（66 单元测试）真实通过；`dist/index.js` 中 `MOXWEBGPU_VERSION` 由 tsup 构建期注入且等于 `1.1.3`。
- 文档修正：README / README.en 版本徽章、npm「已发布」状态、scope 包名 `@codecloud-dev/moxwebgpu` 与 unpkg 路径、单测数 21 → 66。

### 修复 CI 类型检查（1.1.3 内追加）

- `@types/node` 升到 26 后，CI 的 `pnpm exec tsc --noEmit` 报
  `tests/gpu/harness.ts` 找不到 `node:fs` / `process`：`tsconfig.json` 的
  `types` 白名单只列 `@webgpu/types`，旧版 `@types/node` 会被自动带入、
  26 收紧后不再自动解析。已将 `node` 显式加入 `types` 数组（测试代码本就用
  Node API，配置本就该列），而非回退依赖。
- 复核 CI 三步契约全绿：`tsc --noEmit` 0 错误 / `pnpm build` 全产物 /
  `pnpm test` 3 文件 66 用例全过。

## [Unreleased]

### 新增（本轮能力补全）

- **训练底座**：新增零依赖 `SGD`（含 momentum）与 `Adam` 优化器，状态可 `serialize()/load()`；`saveCheckpoint()` / `loadCheckpoint()` 把权重 + 优化器动量一起存成可 JSON 化的对象，支持中断续训、跨机器迁移。
- **safetensors 加载器**：手写最小解析器（零依赖），`listSafetensors()` / `readTensor()` / `loadTensor()` / `loadAll()` 支持 F32/F16/I32/I64，权重可直接读进 GPU 当 leaf tensor。
- **int8 量化**：`quantizeInt8()` / `dequantizeInt8()` 逐张量仿射量化，配套 JSON 安全的序列化。
- **内置 profiler**：`gpu.enableProfiler()` 打开后记录每个 kernel 的 dispatch 次数与 CPU 侧耗时，`report()` 输出可粘贴的表格；关闭时热路径仅一次空判断。
- **device.lost 恢复**：`MoxContext.reinitialize()` 在设备丢失后重新申请 device + 重建缓存（旧设备不可原地复活，叶子张量需重传）。

### 修复

- `autograd` 增加显式 DAG 环检测：循环计算图现在抛清晰错误，不再静默产生错误梯度。
- 叶子张量注册 `FinalizationRegistry` 兜底：调用方忘记 `destroy()` 时，GC 后自动把 GPU buffer 归还池（显式 destroy 会 unregister，不双释放）。
- safetensors F32 读取改为拷贝而非 buffer 视图：头部长度非 4 字节对齐时不再抛 `Float32Array` 对齐错误。

### 说明

`PipelineCache`（shader 按 hash 缓存）此前已存在，本轮未重复实现；多 GPU pass 算子融合仍是路线图项（执行层融合需改 codegen/scheduler，未经验证不贸然开启）。
计划中(见 README 路线图):f16/bf16、tensor-core matmul、多 GPU pass 融合、生态集成。

## [1.1.0] - 2026-11-01

### 变更

- 版本号对齐：1.0.2 → 1.1.0（维护版本，构建链路与依赖更新，无破坏性变更）。

## [1.0.1] - 2026-10-08

### 修复

- **发布阻断级 bug：Node 下 `require`/`import` 即崩溃**。根因：`src/core/buffer.ts` 顶层常量直接引用浏览器 WebGPU 全局 `GPUBufferUsage`，在 Node 环境（无该全局）`import` 时即抛 `ReferenceError`，整包不可用。改为用标准 WebGPU 位值兜底（全局存在时仍走全局），包现在可在 Node 下正常 import；实际 GPU 执行仍需浏览器 / WebGPU 运行时。

## [1.0.0] - 2026-10-07

### 里程碑

- MoX 全家桶首个大版本：moxwebgpu 随 agent-core / moxsh 系列一同升 1.0.0 发布。

## [0.2.0] - 2026-10-02

### 新增

- **任意轴归约**:`sum(axis)` / `mean(axis)` / `max(axis)` / `min(axis)` 现支持
  **任意 rank、任意轴**(负轴从末尾数,`-1` 即最后一轴)。新通用内核
  `axisReduceWgsl`(每输出元素一线程,沿轴串行折叠,维度走 uniform 因此全形状共享
  同一管线);末轴仍走原来的 workgroup 树形快速路径。2D 的 `sum(0)` 从借道
  transpose 改为直连通用内核(单 pass,累加顺序不变)。
- 整型归约可用:`i32` / `u32` 的 `sum` / `max` / `min` 全部支持
  (全局 + 按轴);`argmax` / `argmin` 对整型本就可用。

### 修复

- **i32/u32 归约此前无法编译**(真 bug):累加器 `var acc = uniforms.identity`
  被推断为 f32,与整型输入 `combine` 产生 WGSL 类型错误。现在整型在 shader 内
  对 f32 identity 槽做**显式饱和转换**(`identityTyped`),max/min 的 identity 按
  dtype 取饱和边界(i32:±2147483647…8,u32:0/4294967295)。
- `mean` 对整型输入给出明确报错(提示先 `cast('f32')`),而不是难以理解的
  shader 编译失败。
- **调度器 temp 回收加固**:`runNode` 原用单槽 `prevTemp` 回收中间缓冲,若某算子
  出现 ≥3 个 step(多个中间 temp)会泄漏。现改为 `tempBufs` 数组,本节点分配的
  全部中间 temp 一律回收(当前算子行为不变,属预防性加固)。

### 测试

- GPU e2e +4:3D 任意轴(轴 0/1/2、负轴、mean)、i32 全局、u32 全局(含 0 元素)、
  i32 按轴;单测 +axisReduceOpDef outShape / normAxis 共 4 用例(17 → 21)。

## [0.1.0] - 2026-10-02

首个公开版本。核心、算子、惰性计算图、测试基建与文档全部就绪;
**23 个 GPU 端到端用例在 SwiftShader(CPU 模拟 GPU)上全绿**。

### 新增

**核心(core/)**

- `mox.init()`:一行获取 `MoxContext`(device / queue / pool / pipelines / scheduler 全组装)。
- `BufferPool`:2 的幂字节桶内存池,**storage 与 uniform 严格分池**,
  `live` / `pooled` 统计,稳态 dispatch 几乎零 GPU buffer 分配。
- `PipelineCache`:WGSL 哈希 → compute pipeline 缓存;
  创建后显式 `getCompilationInfo()`,把 WebGPU 的静默失败变成带行列号的可读报错。
- `Kernel`:原始 WGSL 逃生舱,`dispatch()` 只下发 / `run()` 下发并读回。
- dtype 体系:`f32` / `i32` / `u32` + TypedArray 工厂。

**张量与算子(tensor/)**

- `Tensor`:嵌套数组 / TypedArray 构造,链式调用,惰性执行,`toArray` / `item` / `toBuffer` 读回。
- 逐元素:`add` `sub` `mul` `div` `pow` `clamp` + 标量反转 `rsub` `rdiv`,
  支持 1D / 2D 行广播 / 列广播,形状不合法直接抛错。
- 一元 14 个:`neg` `abs` `exp` `log` `sqrt` `sin` `cos` `tanh` `floor` `ceil`
  `relu` `sigmoid` `square` `sign`。
- 归约:全局 `sum` `mean` `max` `min` `argmax` `argmin`(两阶段树形,workgroup=64 / chunk=8);
  按最后一轴 `sum(-1)` 等;2D `sum(0)` 借道 transpose。
  max/min 的 ±Infinity identity 走 uniform 槽运行时传入(绕开 WGSL const-expression 限制)。
- `matmul`:16×16 workgroup 分块,workgroup 内存 tile 累加。
- 形状:`transpose`(2D)、`slice`(≤4D)、`concat`(任意轴,多 chunk 一次直写)、
  `reshape`(**零拷贝视图**,支持 `-1`)。
- `softmax`:数值稳定实现,单 workgroup 融合三遍(max → exp 求和 → 归一)。
- `cast`:f32 ↔ i32 ↔ u32,向零截断。
- 统一算子 API:`max()` 无参 = 归约、`max(-1)` = 按轴、`max(t)` = 元素级;`min` 同理,
  并提供 `maxReduce` / `minReduce` 无歧义别名。

**计算图(graph/)**

- 惰性 DAG:建图零 GPU 开销,`toArray()` / `item()` 时拓扑排序一次性下发;
- 中间 buffer 引用计数,消费者归零瞬间归还内存池;
- 已执行节点缓存结果,重复读回不重算;
- 单 `CommandEncoder` 多 compute pass,一次 `queue.submit`。

**工程与文档**

- 双构建:tsup 产出 ESM / CJS / IIFE(浏览器全局 `MoxWebGPU`)+ 类型声明,运行时零依赖。
- 测试:17 个单元测试(uniform 字节级校验 / 图 / OpDef)+
  **23 个 GPU e2e**(与 CPU 参考实现逐值比对)。
- SwiftShader 测试配方:xvfb + Chrome Vulkan ICD 自动化套壳(`pnpm test:gpu` 一条命令,
  无 GPU 机器 / CI 均可跑真 WebGPU)。
- 微基准:`pnpm bench`(中位数统计,含 add / matmul / 归约 / 链式)。
- 浏览器演示页:液态玻璃设计语言,四张卡片真跑 WebGPU(`pnpm demo`)。
- CI:GitHub Actions,类型检查 + 构建 + 单测 + SwiftShader GPU e2e 双 job。
- 文档:README(中文为主,含 API 参考 / 算子清单 / FAQ)、英文版、
  `docs/ARCHITECTURE.md`(uniform 字节表 / 调度算法 / 踩坑实录)、MIT LICENSE、FUNDING.yml。

### 修复

开发过程中被测试抓出来并固化为设计的缺陷(完整复盘见 docs/ARCHITECTURE.md §8):

- `shared` 是 WGSL 保留字 → workgroup 变量统一改名 `smem`。
- ±Infinity 作为 WGSL const-expression 字面量会报 shader-creation 错误
  → uniform 增加 `identity` 槽位运行时传入,`fmtF32()` 对特殊值直接抛错。
- uniform 地址空间数组 stride 跨实现不一致(SwiftShader 把 `array<u32,4>` 当 16B stride)
  → copy 系 struct 全部改 `vec4<u32>`(208 B → 64 B)。
- argmin 初始候选下标可越界(OOB 读回 0 被误判为最小值)
  → 候选 clamp 至 `min(start + l.x, n - 1u)`。
- BufferPool storage/uniform 混池导致 UNIFORM-only buffer 被当 storage 绑定
  (validation error = 静默 no-op)→ 严格分池 + `releaseUniform()`。
- 每次执行泄漏 scratch UBO → submit 后统一归还池。

[unreleased]: https://mox-site.pages.dev/go?r=moxwebgpu&p=compare/v0.2.0...HEAD
[0.2.0]: https://mox-site.pages.dev/go?r=moxwebgpu&p=releases/tag/v0.2.0
[0.1.0]: https://mox-site.pages.dev/go?r=moxwebgpu&p=releases/tag/v0.1.0
