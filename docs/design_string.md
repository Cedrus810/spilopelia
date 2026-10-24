# Restrained string（CV 空间的有限温度 string）+ 最小编排层：设计方案（2026-10-20，用户已定 S1–S6）

**状态：用户 2026-10-20 已定 S1–S6，全部按建议（"可以"，见第 4 节），当时要求只落设计文档。2026-10-21 用户说"可以往下做"后开工，按第 6 节的顺序施工。**

**依据（已读）：**
- `OpenMM_ES_Plan_v0.3.md`：
  - §7.4：第③类方法要有编排层；string 的力这一层用路径 A，中心是 global parameter；收敛判据按全局规则 §8；
  - §7.5：没有 PLUMED oracle，用解析模型验证；
  - §7.6：P2 是"restrained string + orchestrator 最小版本"；
  - §5.3：提交发生在分段边界。
- `docs/physics_contract.md`：§3（路径 A 版本时序：边界 b 提交的值管 (b, b+n]）、§4（Sidecar 时序）、§6（多 walker 的轮次和续跑）。
- `docs/protocol.md` §7：多 walker 共用一个 Sidecar，启动器，屏障。
- 代码：`sidecar/multi.py`（轮次和 RESULT 的分发）、`runtime/openmm_torchforce.py`（`PathABias`、`SidecarRunner`）、`models/analytic.py`。

**文献核对（2026-10-21）。** [M06] 和 [E07] 的原文都在付费墙后，找不到开放全文，也没有 arXiv 版本。改为读同一组作者的开放全文：
[MRV14] L. Maragliano, B. Roux, E. Vanden-Eijnden, *J. Chem. Theory Comput.* 10, 524 (2014)，https://pmc.ncbi.nlm.nih.gov/articles/PMC6980172 ，它的 §3.1 "String Method with Mean Forces" 复述了 [M06] 的算法。对照结果：
- **已核实，和第 1 节一致：**
  - 约束势 ½κ|θ(x) − z_i|²（Eq. 23）；
  - 平均力估计 −∂W/∂z_α ≈ (κ/T)∫(θ_α(x(t)) − z_α) dt（Eq. 26）；
  - 度规 M_αβ = ⟨Σ_k m_k⁻¹ ∂θ_α/∂x_k ∂θ_β/∂x_k⟩，用时间平均估计（Eq. 4、27）；
  - 演化 z_i ← z_i − h M(z_i)∇W(z_i)（Eq. 19）；
  - 重参数化：沿折线按弧长 l = Σ|z_m − z_{m−1}| 等分（Eq. 20–21，"piecewise linear curve"）。
- **新发现（影响 S-V2、S-V3 的参考解）：** κ 有限时，约束采样估出来的是**平滑后的** W_κ 的梯度：exp(−W_κ(z)/kT) = ∫dz′ exp(−W(z′)/kT) exp(−κ|z′−z|²/(2kT))（Eq. 25），平滑核的方差是 kT/κ。所以有限温度 string 收敛到的是 W_κ 的 MFEP，S-V2、S-V3 的参考路径要在 W_κ 上求（和 eABF 里 naive ABF 的 A_λ 是同一回事）。
- **还没核实：**
  - 端点怎么处理（[MRV14] 没写；S4 的"自由端点"是凭记忆写的）；
  - 检索摘要提到 [M06] 每次迭代里有一步"平滑 string"（smoothing of the string），具体做法看不到原文，没有核实。**这一步没有放进实现**，有偏离的话以后再补。
  - [E07] 只核实到了"演化一步 + 插值重参数化"这个层面（作者网站上的实现说明：web.math.princeton.edu/string）。

**原来凭记忆写的文献条目：**
- [M06] L. Maragliano, A. Fischer, E. Vanden-Eijnden, G. Ciccotti, *J. Chem. Phys.* 125, 024106 (2006)：CV 空间里的 string，平均力由约束 MD 估计，带度规张量 M。
- [E07] W. E, W. Ren, E. Vanden-Eijnden, *J. Chem. Phys.* 126, 164103 (2007)：简化 string，"演化一步 + 等弧长重参数化"。

## 1. 方法是什么

- **string：** CV 空间（d 维）里的一串 image z_0 … z_{N−1}。目标是最小自由能路径（MFEP），在路径上满足 [M(z) ∇F(z)]_⊥ = 0：度规加权的平均力只有沿路径的分量。
- **每次迭代 k：**
  1. **约束采样。** image i 用路径 A 的谐振约束 ½κ|θ(x) − z_i^k|² 跑 T 步，前 D 步当弛豫丢掉。
  2. **估计平均力和度规。** 平均力 ∇F(z_i) ≈ κ⟨z_i − θ⟩_i，差值对周期 CV 要 wrap。度规 M̃_i ≈ ⟨M(x)⟩_i，其中 M_αβ(x) = Σ_j m_j⁻¹ ∂θ_α/∂x_j · ∂θ_β/∂x_j。
  3. **演化。** z_i ← z_i − Δτ · M̃_i · ∇F(z_i)。
  4. **重参数化。** 沿折线按等弧长重新取点（[E07]）。端点只演化，不重参数化。
- **步长的含义。** 一维、M 为常数时，λ = Δτ·κ·M 是"这一步走到约束平均值的比例"：λ = 1 时 z ← ⟨θ⟩，λ > 1 会冲过头。我只报告每次迭代的 λ，不拿它挡运行（全局规则 §8）。
- **路径上的自由能：** 沿 string 对平均力做积分，F(z_i) − F(z_0) = Σ ∇F·Δz（梯形公式）。

## 2. 映射到现有架构（建议）

**核心想法：一个 image 就是一个 walker。** 现有的多 walker 机制已经提供了这里需要的几乎全部东西：

- N 个独立的 MD 进程，由启动器拉起并记录 PID；
- 共用一个 Sidecar，在更新边界做 strict 轮次屏障；
- 一致的 checkpoint 切面，崩溃后逐位续跑。

这些都已经验证过（contract §6）。所以 §7.4 所说的"orchestrator 最小版本"，对 restrained string 来说就是：多 walker 启动器，加上一个 Sidecar 方法 `string`。轨迹池、任务队列、构象存储是 FFS 和 swarms（P3）才需要的，这次不建。

| 部分 | 做法 | 改动 |
|---|---|---|
| 力 | 每个 image 一个 `PathABias`，harmonic bias，`at` 和 `kappa` 是 global parameter（Phase 1 已经有，周期差值也已 wrap） | 无 |
| 迭代边界 | 每 T 步 = update_stride 个段。一个 strict 轮次 = 所有 image 都到了这个边界；Sidecar 在这里算出全部 image 的新中心，再给每个 image 发**它自己的** `at` | `multi.py`：`prepare` 可以返回 {walker: target}，按 walker 分发 RESULT（现在是所有 walker 收到同一张表） |
| 统计 | 迭代内每个段边界的样本都要计入平均（丢掉前 D 步） | `multi.py`：方法除了 `on_round`，还要能看到非更新边界的样本（新增可选钩子 `on_walker_sample`）。现在非更新样本只进 analysis lane |
| 度规 M | MD 端在 §5.5 读数时，用同一个 float64 CVSet 做 autograd，得到 d × 3N 的 Jacobian，按质量加权算出 d × d 的 M，放进 CV_SAMPLE 的可选字段 `metric` | `runtime`（读数）+ 协议加一个可选字段（esc.v2 向后兼容，`docs/protocol.md` 写明） |
| 提交时序 | 路径 A 没有 lag：边界 b 提交的中心管 (b, b+n]（contract §3），所以迭代 k 的样本取 (b_k, b_{k+1}] | 无 |
| 状态 / 续跑 | Sidecar 状态 = 全部 image 的 z、迭代计数、当前迭代的累加量（Σθ、ΣM、样本数），随 CHECKPOINT_DONE 进 MD checkpoint（D3） | 方法自己实现 `state` / `load` |
| 模式 | 只做 strict：每次迭代本来就要等所有 image | async 下拒绝启动 |
| 输出 | 每次迭代一行：全部 z、⟨θ⟩、M̃、∇F、λ、沿 string 的 F 剖面（`string.jsonl`） | 新日志 |

**另一种做法（不推荐，列出来供比较）：** 写一个独立的 orchestrator 进程，在同一个进程里用 N 个 Context 依次跑 `SegmentRunner`，迭代之间直接 `setParameter`。协议不用改，但 image 只能串行，checkpoint 和续跑要重写一遍，而多 walker 那套已经验证过。

## 3. 验证计划（没有 PLUMED oracle，用解析模型，§7.5）

| 编号 | 内容 |
|---|---|
| S-V1 | 纯 numpy，不跑 MD：（a）演化和重参数化与一份独立写的参考实现对照，输入是固定的合成平均力；（b）零温 string：用 Müller–Brown 势的精确梯度代替采样的平均力，收敛后的路径与独立求出的 MEP 比较，鞍点与 scipy 解 ∇U = 0 得到的鞍点比较 |
| S-V2 | 有限温度，Reference 平台：一个粒子在 Müller–Brown 势上（要在 `models/analytic.py` 里新加，长度单位 nm，能量缩放到势垒约 10 kT；z 方向用谐振约束，和 x、y 分离）。CV 取 x、y，此时 F(x, y) = U(x, y) + C 严格成立，M = I/m。参考路径是 **W_κ（U 用方差 kT/κ 的高斯核平滑后）的 MEP**（2026-10-21 核对文献后改，见开头），κ 大时它趋于 U 的 MEP。比较收敛后的 string 到 MEP 的距离和路径上的 F 剖面；误差用几个副本之间的离散来估计，和 V6 一样 |
| S-V3 | 度规（能分辨对错的检查）：同一个粒子，CV 改为绕锚点的极坐标 (r, φ)，单位 nm 和 rad 混合。此时 F(r, φ) = U − kT ln r，M = diag(1/m, 1/(m r²))，参考 MFEP 用零温 string 在这个 F（同样要做 κ 平滑，在 (r, φ) 空间里）和 M 上精确求出。**反向对照：** 取 M = I，收敛到的路径应该明显偏开 |
| S-V4 | runner 和协议：strict 运行和进程内的本地参考逐位一致；image 崩溃后续跑、Sidecar 崩溃后重启续跑都与不中断的运行逐位一致；每个 image 收到的是自己的中心（反向对照：发错 image 会被测出来） |
| S-V5 | ala2 φ/ψ 的 GPU 冒烟（C7eq → C7ax，比如 16 个 image）：只看能跑通、路径合理，不作为正确性证据 |

**收敛：** 不设收敛阈值，按给定的迭代数跑。每次迭代报告 string 的位移，以及 ⟨θ⟩ 的统计误差（迭代内分块估计），由你判断有没有到平台。

## 4. 用户决定（2026-10-20，全部按建议）

| # | 问题 | 决定 |
|---|---|---|
| S1 | 哪种 string | **迭代式 restrained string，带平均力和度规（[M06]）**。on-the-fly string 每一步都要耦合，和分段边界提交不合；swarms 属于 P3，要用到轨迹池 |
| S2 | 架构 | **image = walker，共用一个 Sidecar，新增方法 `string`**（第 2 节）。要改的地方：按 walker 分发 target、方法能看到所有样本、样本里加可选的 `metric` 字段 |
| S3 | 度规 M | **在读数时由 float64 CVSet 的 Jacobian 算出来，按质量加权**。只用 M = I 的话，torsion 这类 CV 的路径不对（S-V3 会用反向对照证明这一点） |
| S4 | 端点 | **自由端点：按平均力演化，不参与重参数化**（[M06] 的做法）。可选：把端点固定在给定的位置 |
| S5 | 弧长用什么度量 | 在 CV 空间里取欧氏弧长。CV 单位不同时（nm 和 rad），等弧长没有唯一定义，**要求你给每个 CV 一个 `scale`**（弧长按 Δθ/scale 算），没给就报错。也可以考虑改用 M 诱导的度量，这需要你定 |
| S6 | 每次迭代的参数 | κ、T（= update_stride × 段长）、D（丢弃的步数）、Δτ、迭代数都由你给，我不设默认值；每次迭代报告 λ。初始 string：在给定的两个端点（可以加中间点）之间线性插值。**S-V2 的参数用户 2026-10-22 已确认**：κ 2000 kJ/mol/nm²、每次迭代 2000 步、丢弃 500 步、λ 0.3、16 个 image、150 次迭代（`experiments/2026-10-21_string/SV2_PLAN.md`） |

## 5. 不做

- 轨迹池、任务队列、构象存储（FFS、swarms 用的，P3）。
- swarms of trajectories、on-the-fly string。
- string 的 async 模式。
- 跨节点的 image（`tcp://`，用户 2026-10-16 决定暂缓）。

## 6. 施工顺序（2026-10-21 开工；文献核对见开头）

1. string 的数值核心（numpy）+ S-V1；**完成（2026-10-21）**：`sidecar/methods/string_method.py`、`models.MullerBrown2D`，S-V1 通过，证据 `experiments/2026-10-21_string/RESULTS.md`。发现：分段线性插值的重参数化在不动点处留下一阶的 (∇U)⊥ ≈ ½k|g∥|Δs，已逐点证实，鞍点和势垒仍是二阶收敛；改用三次样条可以减小它，不在设计内，要不要改由用户定；
2. Müller–Brown 模型 + 读数时的度规 + 协议和 `multi.py` 的扩展；**完成（2026-10-21）**
3. 方法 `string` + S-V2、S-V3、S-V4；**方法和 S-V4 完成（2026-10-21）**；S-V2、S-V3 要跑较长时间，先报计划。**S-V2 2026-10-22 跑完**：string 收敛到 W_κ 的 MEP，剖面在误差内一致，路径偏离 ≤ 0.0047 nm，按分块 SE 看似显著，但 T1 离线核对表明平均力无偏、偏离与平均力采样噪声经软法向模式放大相容（χ² 11.2/14），证据见 RESULTS 的 S-V2 和 T1 两节。**S-V3 2026-10-22 跑完**（参考解按实际三维模型求积分；StringMethod 新增 `fixed_metric` 选项做错误度规反向对照）：两条 string 各自收敛到自己度规的 MFEP，与另一条相差 10–20 倍，度规检查能区分对错；images 12–13 的小偏离只对照了偏小的分块 SE，证据见 RESULTS 的 S-V3 一节。另一个发现：Reference 平台上同一进程里的多个 Context 共用一个随机数流，所以 S-V4 的进程内参考改用 Verlet 积分器（证据见 `experiments/2026-10-21_string/RESULTS.md`）；
4. S-V5 冒烟。**2026-10-22 完成（GPU 工程检查，T3）**：CUDA Graphs 开关下力逐位一致、跨 ±π 的 string、按 image 分发中心、新进程续跑逐位一致（DeterministicForces）、16 个 image 部署，证据 `experiments/2026-10-22_string_ala2/RESULTS.md`。不证明 ala2 路径收敛和性能。

每一步完成后更新文档；长时间的运行先报计划。
