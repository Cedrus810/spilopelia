# OPES_METAD：设计方案（2026-10-19，待用户定）

**状态（2026-10-20）：用户已定 P1–P4（2026-10-19，全部按建议，见第 5 节）。已实现，O-V1–O-V3 和 GPU 冒烟通过（正确性），证据在 `experiments/2026-10-20_opes/RESULTS.md`，约定写进 `docs/physics_contract.md` §5.1。O-V4（FES）2026-10-20 在 183 上跑完（32 × 8 ns）：重加权 FES 在统计误差内等于精确解（RMSE 0.028 kJ/mol，rms z 0.81），表和直接求和的差别在 FES 上 ≤ 0.016 kJ/mol，证据 `experiments/2026-10-20_opes_fes/RESULTS.md`。**

**依据（已读）：** `OpenMM_ES_Plan_v0.3.md` §7.2（OPES 走路径 B 的网格、和 PLUMED 的差异要量化）和 §7.6（P2；用户 2026-10-15：“慢慢实现”），
`docs/physics_contract.md` §5（MetaD 的时序 D1、网格表、非周期表 N1–N3），`docs/protocol.md`。
PLUMED 源码：`/home/ruigengji/plumed-2.10.1/src/opes/OPESmetad.cpp`（2026-10-19 读过；下文的行号都指这个文件）。

## 1. PLUMED 算的是什么

- **bias：** V_n(s) = (1 − 1/γ)·kT·log(P_n(s)/Z_n + ε)（`calculate`，:966–971）。
  - P_n 是对压缩后的 kernel 求和、再除以 KDEnorm（= sum_weights）。
  - kernel = h·(e^{−|d/σ|²/2} − e^{−cutoff²/2})，在 cutoff 处截断（:1663–1676）。
- **沉积（`update`，每 PACE 步一次，第一步不沉积）：**
  - log w = V(s_t)/kT，V 用的是当前 kernel 直接求和，**不经过网格**；
  - sum_weights 加 w，sum_weights² 加 w²，N_eff = (1+Σw)²/(1+Σw²)；
  - σ 不固定时，σ = σ₀·(N_eff·(d+2)/4)^{−1/(4+d)}，并且不小于 SIGMA_MIN；
  - 高度 h = w·Π(σ₀/σ)。
- **压缩：** 新 kernel 如果和已有某个 kernel 的距离（以 σ 为单位）小于 COMPRESSION_THRESHOLD，就合并进去。合并时守恒高度、一阶矩和二阶矩；合并后的 kernel 还会递归地继续尝试合并（:1311–1360、:1378、:1681）。
- **Z_n：** 等于所有 kernel 在各个 kernel 中心处的平均概率。PLUMED 用 delta_kernels 增量更新它（:1170–1230）。
- **默认值：**
  - γ = BARRIER/kT；
  - ε = exp(−BARRIER/((1−1/γ)kT))；
  - cutoff = √(2·BARRIER/((1−1/γ)kT))；
  - COMPRESSION_THRESHOLD = 1；
  - **SIGMA 默认是 ADAPTIVE。** 它在每个 MD 步都更新 CV 的滑动方差（:987–999），统计窗口是 ADAPTIVE_SIGMA_STRIDE，默认 10·PACE；在测够之前不施加 bias。
- **力：** PLUMED 的力取 −Σ(d/σ²)·val，其中 val 是平移过的 kernel 值（:1675）。所以它不等于 −∂V/∂s，差 kT(1−1/γ)/(q·Z·KDEnorm)·Σ h·e^{−c²/2}·d/σ，q = P/Z + ε。
  - **更正（2026-10-20）：** 原来写的"约 1e-8 的相对量"是错的。默认参数下 e^{−c²/2} 正好等于 ε，在没探索过的区域（q ~ ε）这一项和力本身同一个量级。解析双阱上最大到 60 kJ/mol/nm，max |dV/dx| 是 215。闭式表达式和实测差值逐点吻合到 1e-13。证据：`experiments/2026-10-20_opes/RESULTS.md` O-V2。

## 2. 我们怎么做（建议）

| 部分 | 做法 | 理由 |
|---|---|---|
| 状态由谁持有 | Sidecar 持有 kernel 列表和计数器（counter、sum_weights、sum_weights²、Z、KDEnorm、σ₀），随 `CHECKPOINT_DONE` 存进 MD 的 checkpoint（D3） | 和 MetaD 一样；续跑可以逐位一致 |
| 权重和 bias 值 | Sidecar 直接对 kernel 求和，是 PLUMED 公式的 numpy 移植（包括压缩、递归合并、Z 的增量更新、kernel 求和的顺序） | 沉积历史可以和 PLUMED 对齐到舍入误差（用 `plumed driver` 重放对照） |
| MD 端的力 | 路径 B：Sidecar 在用户给的网格上算出 V(s)，作为表提交，按 D1 时序（在 b+1 提交）。周期和非周期规则沿用 contract §5（夹取、读数时检查是否出网格、不允许混合周期） | 这条路已经验证过；PLUMED 的 OPES 本身不用网格，所以表插值带来的误差要量化（§7.2） |
| 时序 | 和 MetaD 的 D1 相同：边界 b 读 CV，w 用 V_b(s_b)，kernel 从 R_{b+1} 起生效；新运行的第一步不沉积 | PLUMED 的 `update` 就是这个顺序 |
| PACE | = segment_steps × update_stride（和 MetaD 一样） | 只能在段边界沉积 |

## 3. 做不到或会不一样的地方

- **ADAPTIVE SIGMA。** PLUMED 每一步都更新 CV 的方差，我们只在段边界读得到 CV（§5.5）。可选的做法：
  (a) 只支持固定 SIGMA；
  (b) 用段边界的样本估计方差，这和 PLUMED 是不同的估计量，要写明；
  (c) 段长设为 1 步（每步同步，会很慢）。
- **网格表和直接求和的差别：** 要像 MetaD 那样量化（contract §5 的做法），内部格子和边上格子分开统计。
- **PLUMED 的力不等于 −∂V/∂s**（见 §1；在没探索过的区域和力同量级，2026-10-20 更正），我们的力是表的导数。V 在每个 kernel 的 cutoff 处有导数跳变，表（V 的样条）跟不上它。两者的差别都写在 contract §5.1。
- **3 维网格的开销：** 每次沉积，Sidecar 要在所有网格节点上对所有 kernel 求一次和。2D（1e4 节点 × 几百个 kernel）没问题；3D（1e6 节点）可能每次要几秒。这种情况可以只更新受新 kernel 影响的那部分节点，但 Z 和 KDEnorm 的变化会作用到所有节点上（V 里的 log(P/Z + ε) 对每个点都要重算），所以必须整张表重算。这一项要实测。

## 4. 验证计划

| 编号 | 内容 |
|---|---|
| O-V1 | Sidecar 和 `plumed driver --noatoms` 重放（READ + OPES_METAD，参数相同，固定 SIGMA）对照：KERNELS 文件里的中心、σ、高度、logweight 逐项比较；bias、rct、zed、neff、nker 逐帧比较；包括会发生压缩和递归合并的序列。容差沿用 MetaD 的舍入误差界推导。另外报告合并决策有没有被舍入误差翻转（逐个对照每次的决策） |
| O-V2 | 表插值和直接求和的差别（内部格子 / 边上格子） |
| O-V3 | runner：strict 运行和本地参考逐位一致（lag-0 反向对照）；崩溃续跑逐位一致；出网格时干净停止 |
| O-V4 | 在解析双阱上做 FES 检查（和 V6 一样的做法，多个副本 + 重加权），要先报计划 |

## 5. 用户决定（2026-10-19，全部按建议）

| # | 问题 | 决定 |
|---|---|---|
| P1 | SIGMA | **第一版只支持固定 SIGMA**（必须显式给出）。ADAPTIVE 等以后再说，到时候用段边界样本估计，写明和 PLUMED 不同 |
| P2 | 第一版的范围 | 单 walker 的 strict / async。支持 BARRIER、BIASFACTOR（包括 inf）、EPSILON、KERNEL_CUTOFF、COMPRESSION_THRESHOLD、SIGMA_MIN、FIXED_SIGMA、NO_ZED、RECURSIVE_MERGE_OFF。**不做** NLIST、EXCLUDED_REGION、EXTRA_BIAS、CALC_WORK、EXPLORE、多 walker（下一步再做） |
| P3 | MD 端的表示 | 路径 B 网格表，网格由用户给（`grid_min/max/bin`）。PLUMED 没有网格，所以这是我们额外要求的参数 |
| P4 | 先验证什么 | O-V1 到 O-V3 先做；O-V4（FES）是长任务，跑之前报计划 |

## 6. 不做

- 不用 PLUMED 的 KERNELS 文件续跑（我们靠 checkpoint 里的完整状态，可以逐位续跑）。
- 不做 OPES_EXPANDED（那是另一类方法，属于 §7 的范围之外）。
