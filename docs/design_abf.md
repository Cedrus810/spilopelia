# ABF 家族第一步：子采样 eABF + CZAR（设计稿 §7.3 ②-a）：设计方案（2026-10-20，用户已定 A1–A6）

**状态（2026-10-20）：用户已定 A1–A6，全部按建议（"可以"，见第 5 节）。用户说"做起来"后已实现；A-V1、A-V2、A-V3、A-V5 通过（正确性），证据在 `experiments/2026-10-20_eabf/RESULTS.md`，约定在 contract §5.2。A-V4（FES）在 183 上跑完，续跑到 32 × 48 ns（2026-10-21 分析）：CZAR 的 FES 在统计误差内等于精确解（RMSE 0.020 kJ/mol，分辨率 0.11 kJ/mol）；naive ABF 的偏差已证实来自 κ 有限造成的平滑。证据在 `experiments/2026-10-20_eabf_fes/RESULTS.md`。** 设计稿 §7.3 那句"drr 已开"要不要标注，用户还没定。

**依据（已读）：**
- 设计稿 `OpenMM_ES_Plan_v0.3.md`：
  - §7.3（不做经典 ABF，以扩展变量 ABF 为基础；②-a 的方案、语义声明、oracle）；
  - §7.5（解析模型）；
  - §5.3、§5.5（分段边界提交；CV 只在段边界读）；
  - §14（虚拟粒子会被 CMMotionRemover 算进质心）。
- `experiments/2026-10-15_ala2_smoke/RESULTS.md` 冒烟 3：λ 必须用一对虚拟粒子的坐标差；和约束、PME、barostat 都不冲突。
- `docs/physics_contract.md` §3–§5（路径 B 的表、时序、非周期表的夹取）。
- PLUMED 源码 `/home/ruigengji/plumed-2.10.1/src/drr/`（2026-10-20 读过，行号指 2.10.1）：
  - `DynamicReferenceRestraining.cpp`：文档在 :45–175；`calculate` 在 :706–797；`update` 在 :798–833；κ、质量、热浴参数在构造函数 :578–604；
  - `DRR.cpp`：`ABF::store_getbias` 在 :429；`CZAR::getGradient` 在 :479；log ρ 的差分模板（`getCountsLogDerivative`）在 :298；分格 `index1D` 在 :73。

**发现（2026-10-20，会影响验证方案）：本地 PLUMED 里没有 DRR。**
- `plumed config module drr` 显示 on，但 `plumed config has boost_serialization` 显示 off。
- DRR 的源码整个包在 `#ifdef __PLUMED_HAS_BOOST_SERIALIZATION` 里（`DynamicReferenceRestraining.cpp:18`），所以 DRR 这个 action 没有编译进去，`plumed manual` 的 action 列表里也没有它（`EXTENDED_LAGRANGIAN` 有）。
- 设计稿 §7.3 里写的"oracle：PLUMED 的 drr 模块（本地编译的 PLUMED 里已开）"因此不成立。见决定 A6。

## 1. ABF 和 eABF 的区别

- **ABF（经典）：**
  - bias 直接加在 CV ξ(x) 上；
  - 平均力 dA/dξ = −⟨F_ξ⟩_ξ，要用**每一步的体系总力**投影到 ξ 上来估计；对弯曲的 CV，投影还要用到 ξ 的二阶导数（逆梯度或 den Otter 公式）；
  - 每一步按当前这个格子的平均力，对 ξ 施加大小相等、方向相反的力。
  - 在我们这里不可行：每一步都要把 N×3 的力从 GPU 搬到 CPU，并且要做投影（§7.3）。
- **eABF（扩展变量 ABF）：**
  - 给每个 CV 配一个虚拟变量 λ，用弹簧 ½κ(ξ − λ)² 连起来；
  - ABF 的 bias 加在 λ 上，不加在 ξ 上；
  - λ 上的瞬时力就是弹簧力 κ(ξ − λ)，所以**不需要体系总力，也不需要二阶导数**；
  - λ 拖着 ξ 走，ξ 被间接加强采样。
- **自由能怎么读：**
  - 沿 λ 的平均力（"naive ABF"）给出的是扩展体系的自由能，κ 有限时有偏差；
  - **CZAR**（Lesage 等）按 ξ 分格，给出物理 CV 的无偏梯度：dA/dξ = −kT·d ln ρ̃(ξ)/dξ + κ(⟨λ⟩_ξ − ξ)，其中 ρ̃ 是有偏的 ξ 直方图（PLUMED DRR 文档 :70–75，`DRR.cpp:479`、:298）。
- **我们的 ②-a 和 PLUMED DRR 的区别**（§7.3 已经声明过）：
  - 统计只在段边界取样；bias 按段提交；
  - λ 是 OpenMM 里的一对虚拟粒子，由体系自己的积分器推进，而不是由 PLUMED 自己的 Langevin 积分器推进；
  - 所以这和每步更新的 eABF 不是同一个动力学历史，正确性要在 FES 层面验证。

## 2. PLUMED DRR 算的是什么（源码）

- **κ 的默认值**：kT/(格宽)²（:584–585）。
- **λ 的质量**：κτ²/(4π²)，τ 默认 0.5 ps（:600）。
- **λ 的积分**：PLUMED 自己用 Langevin 积分（BAOAB 式，摩擦 FRICTION 默认 8/ps，温度 EXTTEMP 默认等于体系温度）。
- **ABF 网格（按 λ 分格）**（`store_getbias`，:429）：
  - 每个样本先把这一格的计数 +1，累加弹簧力 κ(ξ − λ)；
  - 再算 bias 力 = −factor · ⟨累加力⟩，factor = clamp(2·count/FULLSAMPLES − 1, 0, MAXFACTOR)，FULLSAMPLES 默认 500；
  - λ 在网格外时 bias 为 0。
- **CZAR 网格（按 ξ 分格，ZGRID_* 默认和 GRID_* 相同）**（:479）：
  - 梯度 = −⟨累加力⟩/count − kT · d ln count / dξ；
  - d ln count 用中心差分；非周期轴的两端用二阶单边差分；相邻格计数为 0 时，这一项取 0。
- **分格**：floor((x − min)/宽)，恰好落在 max 上的值归到最后一格（`DRR.cpp:73`）。
- **离线重放的可能**（等决定 A6）：`EXTERNAL_FORCE` + `EXTERNAL_FICT` + `NOBIAS` 可以把外部给的 (ξ, λ, 弹簧力) 序列喂进 CZAR 估计量（外部力分支 :775–790）。CZAR 的 store 按 ξ 分格；外部力模式下 ABF 网格也按 ARG 分格，所以要验证"按 λ 分格的 ABF"，需要再开一个以 λ 为 ARG 的 DRR。

## 3. 我们怎么做（建议）

| 部分 | 做法 | 理由 / 依据 |
|---|---|---|
| λ | 每个 CV 配一对虚拟粒子，λ = x₂ − x₁，用 `CustomCompoundBondForce` 读出；两个粒子用 k = 0 的 bond 连成同一个分子 | 冒烟 3：用单个粒子的绝对坐标在 CUDA 上会跳一个盒长 |
| 力 | 路径 B：`CustomCVForce("Σ ½κ_i (ξ_i − λ_i)² + table(λ…)")`，ξ 是 TorchForce CV，λ 是上面的读数。弹簧是解析表达式，ABF bias 是表 | 表的机制已经验证过（G0、contract §5）；弹簧作用在 ξ 上，所以 ξ 被拖着走 |
| bias 表 | 表的值 = −∫ factor·⟨F⟩ dλ。一维时直接累积积分（梯形）。二维、三维时平均力场不一定是梯度场，需要做最小二乘 / Poisson 积分（colvars 就是这么做的）。PLUMED 直接施加力，不需要势能 | OpenMM 的表只能表示势能，力是它的导数；见决定 A3 |
| 统计 | 每个段边界读一次 (ξ, λ)，Sidecar 累加 ABF 网格（按 λ 分格）和 CZAR 网格（按 ξ 分格），公式和 PLUMED 相同（含 FULLSAMPLES 渐进），只是只在段边界取样 | §5.5 |
| 提交时序 | 和 MetaD 一样：边界 b 的样本进入统计，新表在 b + 1 提交（D1，lag 1）。PLUMED 是"本步样本先进统计，再用新 bias 算本步的力"；我们只能在段边界做，这是 ②-a 已经声明过的语义差别 | contract §5；具体要不要 lag 1，见决定 A2 |
| λ 的动力学 | 由体系的积分器推进：温度和摩擦都等于体系的。每个虚拟粒子质量 2·m_λ，使相对坐标的约化质量等于 m_λ = κτ²/(4π²) | PLUMED 的 FRICTION 和 EXTTEMP 我们无法单独设置；这个差别写明 |
| 质心移除 | CMMotionRemover 对所有粒子减去同一个速度，x₂ − x₁ 的速度不变，所以 λ 不受影响（推导；可以在 A-V2 里顺手核实） | §14 |
| 状态 / 续跑 | Sidecar 状态 = 两张网格的计数和累加力，进 MD checkpoint（D3），可以逐位续跑；虚拟粒子的坐标和速度在 OpenMM checkpoint 里 | 和 MetaD 一样 |
| 输出 | 每次提交记录网格摘要；运行结束时（以及每个 checkpoint）写出 CZAR 梯度、naive ABF 梯度、一维积分得到的 PMF | 相当于 PLUMED 的 `.czar.grad` / `.abf.grad` / `.pmf` |

## 4. 验证计划

| 编号 | 内容 |
|---|---|
| A-V1 | 估计量（不跑 MD）：ABF 和 CZAR 的累加、FULLSAMPLES 渐进、分格（含 max 上的点、网格外的点）、log ρ 的差分模板（中心、两端单边、周期轴、计数为 0 的格）、一维积分，都和一份独立写的 numpy 参考对照。有 PLUMED oracle 的话（A6），再加 DRR `EXTERNAL_FORCE` + `NOBIAS` 重放 |
| A-V2 | 力（Reference 平台）：弹簧加表的能量和力，对 ξ 的原子和对两个虚拟粒子都和解析值比较；λ 的读数等于坐标差；CMMotionRemover 下 λ 的速度不变 |
| A-V3 | runner：strict 运行和进程内的本地参考逐位一致（lag 的反向对照）；崩溃后续跑逐位一致；λ 出网格时的行为符合决定 A5 |
| A-V4 | FES（长任务，跑之前报计划）：解析双阱，CV 是精确的 x，和 V6 / O-V4 用同样的统计，比较 CZAR 的 FES 和精确 F(x)；naive ABF 的偏差另外报告 |
| A-V5 | ala2 φ/ψ 的 GPU 冒烟（一维 φ；二维要等 A3） |

## 5. 用户决定（2026-10-20，全部按建议）

| # | 问题 | 决定 |
|---|---|---|
| A1 | 第一版的范围 | eABF + CZAR（同时输出 naive ABF），单 walker，strict 和 async 都做。不做 UI 估计量、多 walker、egABF、FUNN / CFF / spectral（P4） |
| A2 | 提交时序 | **和 MetaD 的 D1 一样（lag 1）**：边界 b 的样本进入统计，新表在 b + 1 提交。理由是可以复用已经验证过的那套机制，而且新表不会作用到读出这个样本时的那一步 |
| A3 | 维度 | **第一版只做一维**（积分是精确的）。二维、三维要做 Poisson / 最小二乘积分，这会带来积分误差，PLUMED 那边没有对应的东西，放到第二步再做 |
| A4 | κ、τ、FULLSAMPLES、MAXFACTOR 的默认值 | **用 PLUMED 的默认值**：κ = kT/格宽²，τ = 0.5 ps，FULLSAMPLES 500，MAXFACTOR 1。注意：我们只在段边界计数，所以 FULLSAMPLES 数的是段边界样本，不是 MD 步 |
| A5 | λ 出网格 | **和 PLUMED 一样，不停止运行**：网格外不计数，bias 为 0（表的夹取正好让力为 0）。要不要加墙由你在配置里写（PLUMED 的例子是对 fict 加 UPPER/LOWER_WALLS）。这需要允许在 λ 上加墙，作为表达式里的一项 |
| A6 | 数值 oracle | (a) **你**重新编译 `plumed4dev`，打开 boost serialization，DRR 就能用，A-V1 可以加上 PLUMED 重放；(b) 不要 PLUMED oracle，只用独立的 numpy 参考加解析 FES。**我建议先按 (b) 做**，你什么时候重新编译了，再补 (a)。我不会自己去重新编译 PLUMED 或安装 boost |

另外：设计稿 §7.3 里"PLUMED drr 模块已开"那句不对（见开头的"发现"）。要不要在设计稿里标注，由你决定。

## 6. 不做

- 经典 ABF（要每步的总力投影，§7.3）。
- 每步统计的 eABF（②-b，要等 `PythonTorchForce`）。
- UI 估计量、egABF、多 walker 共享 ABF 网格（以后再说）。
