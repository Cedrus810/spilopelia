# 边界 CV 读数（§5.5）的提速：设计稿（2026-11-22；RO1–RO3 用户"可以"；O1 已实现，只改了 Steinhardt，见 `experiments/2026-11-22_readout/RESULTS.md`）

来由：用户 2026-11-22 对 Claude"要我先写边界读数的设计稿吗？"答"可以"。只写方案，等用户定了 RO1–RO3 再动代码。

## 必读

| 文件 | 为什么读 |
|---|---|
| `OpenMM_ES_Plan_v0.3.md` §5.5 | 读数路径的原始定义：段边界 `getState(getPositions=True)` + 同一个 CVSet 图的 float64 求值，`torch.no_grad()` 内 |
| `docs/physics_contract.md` §3（"CV readout (§5.5)"）、§1 开头的"Supported call modes"、§1.1 / §1.4 / §1.5 | 读数的约定；(a) 需梯度 / (b) 只取值两种调用模式；pair / hydration / Steinhardt 的开关和截断 |
| `experiments/2026-11-20_cvgraph/profile_neighbor/RESULTS.md`、`experiments/2026-11-22_q6_csr/RESULTS.md` | 读数开销的证据（下面 §1） |

## 0. 用户原话

- 2026-11-22："可以"（Claude 问："要我先写边界读数的设计稿吗？"）
- 2026-11-22："可以"（Claude 问："RO1–RO3 都按建议定吗？"）→ RO1 = O1，RO2 = Steinhardt / hydration / 带 cutoff 的 coordination、contacts，RO3 = 接受舍入级差异

## 1. 现状和证据

- 读数 = `PathABias.evaluate_cvs`：State 坐标（float64）进 `readout`（`torch.jit.script(CVSet)`，`readout_device` 默认 cuda），在
  `torch.no_grad()` 里求全部 CV。两条力后端（TorchForce / MOLINK）共用这一个读数，所以两腿的 colvar、Sidecar 样本、hill 中心是同一套数。
- 开销（fulda RTX 5090，DHFR 复杂负载 31 个 CV，`--no-metad`，每 500 步一个边界）：nsys 里只在边界出现的 torch kernel 摊到每步 **361 µs**
  （0.8.8 与 0.8.10 两次相同；`CatArrayBatchedCopy` 145、`fused_div_pow_add…` 89、`Kernel2` 54 …），即每个边界约 **180 ms**。0.8.10 下整步中位数
  535 µs 不含这部分，平均每步实际约 535 + 361 µs。
- 2080 Ti（11 GB）上同一负载在边界读数处 OOM（`backends/torch/steinhardt.py` 的 forward，`experiments/2026-11-20_cvgraph/smoke_180_complex/`）。
- 原因（读源码）：`SteinhardtBlock` 在构造时把"中心 × 邻居"的**全部**对展开成 `pi / pj / pc`（q6 对全部 7023 个水氧 ≈ 4.9e7 对，每个 int64 缓冲约 390 MB），
  forward 对每一对都算 float64 的开关、Y_lm 幂表（(P, l+1) 张量若干个）。截断外的对 σ 恰为 0，算了也白算。`HydrationBlock` 同理但对数少（7023 × 256 ≈ 1.8e6）。
  【未核实】各 CV 族在读数里各占多少：nsys 只看到 torch kernel 名，没有按 CV 拆；第 0 步先测。

## 2. 方案

| # | 做法 | 好处 | 代价 / 风险 |
|---|---|---|---|
| O1 | **只取值模式下先筛对**：`torch.is_grad_enabled()` 为假（读数）时，Steinhardt / hydration / 带截断的 pair CV 先按块算全部对的 r²（float64，和开关里截断用的同一个比较），只留 r² < cutoff² 的对，再用原公式算它们 | 语义不变：被去掉的对贡献恰为 0（Steinhardt / pair 的 taper 在 r ≥ cutoff 时 (1−t)³ = 0；hydration 的因子在 r ≥ r_off 时恰为 1）；两腿仍共用同一读数；顺带解决 2080 Ti 上的 OOM | 求和顺序变了，读数和现在差舍入级（float64，~1e-16 相对），不再和旧输出逐位相同；TorchForce 力路径（需梯度）走原来的稠密路径，不受影响——但要验证 `torch.jit.freeze` 不会把 `is_grad_enabled()` 常量化 |
| O2 | 读数改用 MOLINK 模块每步已经算出的 CV 值（模块的 cv 输出） | 几乎零开销 | 模块拿到的是 float32 坐标（MOLINK ABI），值和 float64 读数差 ~1e-7 相对；TorchForce 腿没有这个输出，两腿读数不再是同一套数；要改 contract §5.5 和 v0.3 §5.5；要 molink 暴露读 cv 缓冲的接口 |
| O3 | 读数放到另一个 CUDA 流 / 线程，和 MD 重叠 | 不改数值 | strict 模式下 commit 要等读数，重叠不了多少；同步点语义变复杂；只是把 180 ms 藏起来，不是变少 |
| O4 | 读数放 CPU（numpy float64 + 格子表） | 不占 GPU | 7023 个中心的 Y_lm 在 CPU 上更慢，且要新写一套实现 |

**建议 O1**：唯一既保住 §5.5 语义（同一个 CVSet 图、float64、两腿同一读数）又直接减少计算量的方案。

### O1 的具体做法

1. `SteinhardtBlock`、`HydrationBlock`、pair 块（coordination / contacts，仅当设了 `cutoff`）各加一个只取值分支：
   `if not torch.is_grad_enabled() and <对数大于阈值>:` 走筛选路径，否则原样。阈值只是性能开关（小 CV 不值得分块），不影响数值语义。
2. 筛选：中心按块（比如每块 512 个），块内对全部邻居算 d = x_j − x_i（float64，同样的最小像），r² < cutoff² 且 j ≠ i 的留下；得到候选
   (centre, neighbour) 索引后，用和稠密路径**同一段**公式（抽成一个函数）算 σ、Y_lm、q̃。LOCAL_Q 的 LOCAL 对同样按 LOCAL cutoff 筛。
3. 构造时不再强制展开全部对：只取值路径只需要中心 / 邻居列表。但 TorchForce 力路径仍要稠密的 `pi / pj / pc`——改成第一次走稠密路径时
   才生成（惰性），MOLINK 腿（只用读数）就不再占这几百 MB。【待定】惰性缓冲在 TorchScript 里的写法，施工时核实；不行就保持构造时生成。
4. 不改：TorchForce 力（需梯度路径）、`metric_from_state`（需梯度，string 用）、MOLINK 模块、Sidecar 协议、contract 的语义条款
   （只在 contract §3 "CV readout" 下补一句"只取值模式下截断外的对不参与求值，数值等于全部对，差在求和舍入"）。

## 3. 要用户定的

| # | 问题 | 建议 |
|---|---|---|
| RO1 | 选哪个方案 | O1 |
| RO2 | O1 覆盖哪些 CV | Steinhardt（q4 / q6 / local_q*）、hydration、带 `cutoff` 的 coordination / contacts；不带截断的 pair CV、RMSD / PATHMSD / 几何 CV 不动 |
| RO3 | 读数和现在差舍入级、不再与旧输出逐位相同（续跑仍逐位：同一代码前后一致） | 接受；验收界 = float64 舍入级（见 RV2） |

## 4. 验证

| # | 检查 |
|---|---|
| RV0 | 第 0 步（施工前）：fulda 上按 CV 族分别计时现在的读数（复杂负载的 31 个 CV），确认大头在 q6 |
| RV1 | TorchForce 力路径不变：同一 CVSet 在需梯度模式下的值 / 力与改前逐位相同（ala2 + DHFR 子集）；scripted + frozen 模块里 `is_grad_enabled()` 的行为 |
| RV2 | 筛选路径 vs 稠密路径：DHFR q6（全部水氧）、hydration、带截断 coordination，crd + 扰动帧，\|Δ\| ≤ 1e3 × eps64 × 量级（舍入级）；含"恰在截断上"的构造帧 |
| RV3 | 现有测试：`tests/torch_backend`、`tests/molink`、`tests/api`、Steinhardt / hydration 的 PLUMED 对拍（181 / 183） |
| RV4 | 计时：fulda 复杂负载每边界读数时间、摊到每步的值（目标：从 ~180 ms / 边界降到几 ms，【推断】未测）；2080 Ti（180 / 181 / 183）上同一负载不再 OOM |
| RV5 | 续跑逐位：SegmentRunner 崩溃续跑（现有 runner 测试） |

## 未确认（Claude 推断）

- 读数开销主要来自 q6 的稠密对（O(N²) ≈ 4.9e7 对的 float64 运算和张量），hydration 次之；按 CV 族的实测见 RV0。
- `torch.is_grad_enabled()` 能在 TorchScript 里用、且 `torch.jit.freeze` 不会把它常量化；不成立时改用显式参数（readout 用一个单独 script 的只取值模块）。
- 筛选后读数每边界几 ms：按 4.9e7 次 float64 距离（5090 上约 1 ms 量级）+ 约 7e4 对的完整求值估的，没测。
