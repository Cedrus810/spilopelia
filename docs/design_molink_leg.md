# MOLINK 力后端与 CV 扩展路线

创建：2026-11-05；现状整理：2026-11-13（实验记录到 11-11）。设计基准和物理／时序约定不变。

**当前状态**：`ost_geom_bias` 源码 0.8.0；M1 / M2、coordination / contacts、secondary DRMSD、RMSD / gyrate、
A1 hydration、A2 groups / COMBINE、A3 PATHMSD 均已实现。A5 由 MOLINK 提供 OpenMM 邻居对，hydration 已接入。
完整能力／性能入口见 `docs/STATUS.md`，新交接见 `docs/HANDOVER_2026-11-13.md`。

**A4 secondary OPTIMAL / SIMPLE 已于 2026-11-13 完成正确性（模块 0.8.1，见 §3.2；`build/molink/` 已换成 0.8.1，5090 已测）**；A6 Q4/Q6 的底座接口已具备，消费者仍需设计和验证。
与 CV 扩展并行整理统一 API、版本／证据和条件性执行优化（Atlas §5.4、§7）。本次只整理文档，未实施新代码或计算。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `OpenMM_ES_Plan_v0.3.md`（全文，特别是 §0.1.1 最后一条、§4、§7、§13） | 设计基准和这次的修订 |
| `docs/physics_contract.md` §1–§5 | CV / bias / 时序的约定；MOLINK 腿必须和它一致 |
| `/home/ruigengji/molink/docs/ABI_MODULE_LOADER_DESIGN.md` §2.3–§2.10 | 模块接口：标准缓冲区、create JSON、create 失败原因、表格、CPU 中转 |
| `experiments/2026-11-03_molink_abi_align/RESULTS.md` | 第一个模块（φ/ψ）的写法、错误路径和对拍 |
| `docs/STATUS.md` 当前性能表及其 RESULTS 链接 | φ/ψ、重 CV MetaD、RMSD、PATHMSD、水合数的计时范围 |

## 0. 用户原话

- 2026-11-02："我们先做 试验。。。 当然 可以这么加。。。"（当时 §13 不改）；"你可以写一个 新的 so是吧 （？  因为项目是热的。。。然后再合并so？）"；"abi.h 外层 写一些"
- 2026-11-05："根据当前结果 我认为 MOLINKForce 已经开始大搞特搞起来了 同意吗"（我起初误标为 11-04，2026-11-05 更正）
- 2026-11-05："你可以转起来。。。。明确 MOLINK 做起来 多个方法 都做起来"
- 2026-11-07："rmsd 我们要换算法。。。（这个不着急"
- 2026-11-08："rmsd  这个问题  Fused QCP / Jacobi 还是  GPU-Q-J 这是我查到的方法"；Claude 回答建议用 Jacobi、融合进求协方差的 kernel，然后问"要我把这个方案写进 `docs/design_molink_leg.md` 的 M3 RMSD 一节吗？只写方案，不写代码。"，用户："可以"
- 2026-11-08（看了 MOLINK 未做清单之后）："gyrate 做  hydration（水合数） 做   ML-CV → 等对面写完 jax 推理接口 怕不是 叫 对面接jax （写为远期目标）"
- 2026-11-10（Claude 读完 `spilopelia_GPU_CV_Atlas_2026-11-10.md` 后问"这份 Atlas 是要成为新的设计基准……还是只作为参考用的候选库？"）："我 觉得 不是不可以 我们往大做一做"；接着："然后彻底就可以压死jax plumed"；"两边优势就差出来了"；"我们的 优势 叫做原生 abi cuda  的openmm插件 对面是lmp的 配套玩意儿"
- molink 窗口转述（本窗口没见原文）：2026-11-02 "cv 应该丢给 openmm-ES 因为 molink 是 各种乱七八糟 玩意儿的  基础底座"——CV / bias 模块由 openmm-ES 写，molink 只做运行时。

## 1. 事实（已核实）

| 事实 | 出处 |
|---|---|
| 5090、DHFR mixed，φ/ψ umbrella 每步额外开销：MOLINK +0.0035 ms，TorchForce 路径 A +0.246 ms，openmm-plumed +0.15–0.17 ms，原生 CustomCVForce +0.017 ms；同一组坐标上三边 bias 能量差 ≤ 7.7e-4 kJ/mol | `experiments/2026-11-04_molink_vs_torch_5090/RESULTS.md` |
| TorchForce 的额外开销里 +0.161 ms 是插件自身的固定开销（空模块），在 TorchForce 里去不掉 | 同上；`experiments/2026-11-02_torchforce_floor/` |
| 模块接口：坐标 / 力是 float32、system 序、未折回；能量 double；全局参数在 host 只读缓冲区里按值传给 kernel；周期体系另发 host 的 `box`（double[9]）；表格是一块 device 只读 double 数组，插值由模块自己做 | molink 装载器设计稿 §2.3、§2.4、§2.9 |
| `PathABias(..., add_to_system=False)` 只建 float64 读数图、不往 System 里加力；runner 的读数、全局参数（`setParameter`）、checkpoint 都不依赖力是哪个 Force | `runtime/openmm_torchforce.py` :94–:170 |
| MOLINKForce 在 CPU / Reference 平台上有"宿主中转"实现（坐标拷到 GPU 算，力拷回），minimize 走兜底时不再报错 | molink 设计稿 §2.10（对方报告，本窗口没复跑） |

- molink-a3（2026-11-05，对方报告）：这个窗口负责 MOLINKForce 插件和装载器，插件有改动去找它；K2 (a)（宿主算样条系数放进表、模块只求值）在表格约定（§2.9）之内，插件不用改；`ldr-20261104T163859` 构建仍然有效；11-04 新编的 `build/arch-sm120-20261104`、`build/arch-sm89-20261104` 只编过、没在 5090 / 4090 上测过，先别用。

## 2. 架构

- **两条腿，同一份配置。** 用户写的 CV / bias 配置不变；`run:` 里新加一个可选键选力的后端，默认仍是 TorchForce（决定 K1）。
- **方法层不动。** Sidecar、协议 esc.v2、段边界时序（D1）、checkpoint 与续跑、多 walker，都不关心力是谁算的。CV 读数仍用 `PathABias` 的 float64 读数图（`add_to_system=False`），所以 colvar、Sidecar 样本、string 的度规都和 TorchForce 腿完全相同。
- **模块位置。** CUDA / host spline 源码和 `build.sh` 在 `src/om_sampling/backends/molink/`；`.so` 编译到项目内构建目录，不装进环境。`runtime/molink_force.py` 已有 `PathAMolink`、`PathBMolink`、`PathBEABFMolink`。
- **全局参数名、顺序和 TorchForce 腿相同**（`<bias>_<kappa|at>_<cv>`），所以 umbrella 窗口、schedule（MOVINGRESTRAINT）、string 的中心下发都不用改。
- **精度**：坐标是 float32（ABI 约定），double 精度下也只有 float32 级。对拍按 mixed 精度的噪声尺度来定容差。

## 3. 路线（每一步：模块 + 对拍 + 同卡计时）

| 阶段 | 已实现内容 | 当前边界 |
|---|---|---|
| M1 | 基本几何、静态 harmonic/walls、schedule、`run.force_backend` | TorchForce 仍为默认，无静默 fallback |
| M1b / A2 | COM / CENTER、组点几何、非嵌套 COMBINE | 0.6.0 起；每模块最多 128 组；单独性能与扩展 runner 组合按交付范围补齐 |
| M2 | 1–3D 样条表，MetaD / OPES 组装器，eABF 1D / 2D；**2026-11-18 起同一张表也承载 OPES_EXPLORE / VES / OPES_EXPANDED**（PathBMolink 与 PathBMetaD 共用 `_init_table_spec`）；**PBMetaD：模块 0.8.7 原生组合器 + `PathBPBMolink`（`docs/design_pbmetad_molink.md`，11-18 16:25 换进 `build/molink/`，默认路径 `tests/molink` 171 passed）** | K2=(a) 已采用；已有 MetaD / eABF 对拍和部分恢复；三种新方法：DoubleWell2D strict 崩溃续跑逐位 + 终表对拍 + ala2 api.Job 冒烟（`experiments/2026-11-18_molink_new_tables/RESULTS.md`）；MOLINK 多 walker / 5090 计时待补 |
| M3 | coordination / contacts、alpha / antibeta DRMSD、RMSD OPTIMAL / SIMPLE、PATHMSD s/z | 已有 5090 计时；secondary OPTIMAL / SIMPLE 2026-11-13 完成（0.8.1），5090 已测 |
| M3+ / A1 | gyrate、hydration、精确乘积梯度及可选 neighbour 模式 | gyrate 单独计时待补；hydration 每 CV 溶质 ≤256，邻居模式默认关 |
| M4 / E1 | `api.Job` 后端选择、identity、已有性能账本 | 邻居模式尚未暴露为 `run:` 配置；当前测试／构建和发布证据待统一整理 |

近期顺序见 §3.2：A1 / A2 / A3 完成，A5 hydration 集成完成；接续 A4，再按科学需求选择 A6 或后续族。

### 每个模块的验证模板

1. 解析梯度 vs 有限差分（CPU，double）；
2. 和 numpy 参考（`cv/reference.py`、`bias/reference.py`）比 CV、能量、力；
3. 和 TorchForce 腿在同一组坐标上对拍（mixed / double；容差 = TorchForce 自己 mixed vs double 噪声的几倍，写明推法）；
4. 错误路径：每一条都核对报错信息，不只看返回码；
5. runner：同一已验证确定性配置下 strict 运行与恢复逐位一致；多线程归约使用固定顺序。跨 Context 整轨迹对照需匹配 `DeterministicForces`，不能只凭相同种子；
6. 同卡、同一次运行的计时（base / 原生 / TorchForce / MOLINK / openmm-plumed），只有在 5090 / 4090 上的数才能下性能结论。

### 3.1 M3：RMSD / PATHMSD（11-08 方案，已实现至 0.8.0）

R1、R2 和相应 R4 计时已完成；R3=A4 2026-11-13 完成，含 5090 计时（`experiments/2026-11-13_molink_ss_rmsd/RESULTS.md`）。当前实现证据分别为 `experiments/2026-11-08_molink_rmsd/RESULTS.md`、`experiments/2026-11-11_molink_pathmsd/RESULTS.md`。

**语义不变**：全部照 `docs/rmsd_path.md`（= PLUMED 2.10 `RMSD` / `PATHMSD`）：两套权重 w′（对齐）/ w（位移）各自归一；用 w′ 求中心；OPTIMAL 由 4×4 四元数矩阵最低特征值的特征向量给出 R，d² 用 R 直接重算（PLUMED 的 safe 模式）；SIMPLE 不旋转；PBC 按给定顺序链式接成整体；`SQUARED`；PATHMSD 的 s / z。`type` 必填，不支持 `NEIGH_SIZE` / `EPSILON`，退化的最低特征值不做特殊处理（和 PLUMED 一样）。

**当前求解器：4×4 cyclic Jacobi，float64，由一个线程执行并融合在 MSD kernel 内；最多 10 轮，非对角项全零时早停，第 5 轮起置零可忽略的小项。**

| 候选 | 结论 | 理由 |
|---|---|---|
| QCP（Theobald：Newton 法求特征多项式最大根） | 不用 | 只给一个特征值；力要特征向量，伴随矩阵求法在两个特征值接近时不准；w′ ≠ w 的梯度用 PLUMED 的一阶微扰，要全部 4 对特征值和特征向量（`rmsd_path.md`，"gradient, w′ ≠ w"） |
| GPU-Q-J（Hung, Guerquin, Samudrala 2011） | 求解器就是 4×4 cyclic Jacobi，采用；它的并行布局（一个线程负责一对结构，批量上千对）不适用于 RMSD / PATHMSD | MD 每一步只有 1 个结构对 F 个参考（RMSD：F = 1；PATHMSD：几帧），耗时在 O(N) 的中心 / 协方差归约和力的回填，4×4 是常数级。**例外：二级结构的 optimal / simple**（每步几百到上万段，每段 30 个原子的小 RMSD）正好是这种批量情形，那里按"一个线程（或一个 warp）负责一段"的布局做 |
| 反复平方（TorchForce 腿 w′ = w 时用，`backends/torch/rmsd.py:5-8`，10-31 为减少 torch kernel 数而换） | MOLINK 里不用 | 换它的理由是 torch 里每次 Jacobi 旋转都要一串小 kernel；在 CUDA 的单线程里这个问题不存在。Jacobi 两种权重共用一条路径，也不会出现"能隙比接近 1 时收敛不了"的情况 |

轮数上限为源码的 `kJacobiSweeps = 10`；收敛／边界验证见 R1 报告。不要把上限描述为所有输入都执行固定 10 轮。

**kernel 布局**（和 0.3.0 的 pair / secondary 一样：固定的归约树、不用原子操作、scratch 在第一次 enqueue 时 cudaMalloc 一次、地址固定、不和主机同步）：

1. **msdKernel**：每个 (MSD 块, 参考帧) 一个 block，线程循环遍历原子：
   - (a) PBC 链式接整体 = 对 mic(x_{i+1} − x_i) 做块内前缀和（固定顺序的 scan）；
   - (b) 用 w′ 求中心；
   - (c) 求 rr01 = Σ w′_i (x_i − c′) ⊗ y_i（9 个和），由线程 0 组成 4×4 矩阵，做 Jacobi，得到 R（w′ ≠ w 时还保留全部特征对）；
   - (d) d² = Σ w_i |x_i − c′ − R y_i|² 直接求和（不用展开式，避免相消），同时把 ∂d²/∂x_i 写进 scratch。

   全程 float64（坐标按 ABI 是 float32，读进来后升精度）。参考帧和权重在 create 时上传到 device，形状固定。
2. **组合与回力**：每个 MSD 块由线程 0 按固定顺序算 PATHMSD 的 s / z（或者直接取 d / d²），再按现有的项（静态 bias / 路径 B 表 / eABF）得到 dE/dCV；然后每个原子一个线程，按固定的帧顺序累加 Σ_k (∂E/∂d_k) ∂d_k/∂x_i，不用原子操作。链式接整体只是按镜像平移（分段常数），导数直接穿过。w′ = w 时用 Hellmann–Feynman（R 视为常数）；w′ ≠ w 时用 PLUMED 的一阶微扰（`rmsd_path.md`）。
3. 已采用编号：9 = RMSD / gyrate，10 = hydration，11 = COMBINE，12 = PATHMSD。PATHMSD 用帧 MSD 条目、`pathKernel` 和 `pathGradKernel`，同一路径 s/z 共用帧；布局与误差界以 A3 报告为准。

**步骤**（每一步都按 §3 的验证模板，另加下面列出的检查）：

| 步 | 内容 | 额外检查 |
|---|---|---|
| R1 | `rmsd` optimal / simple，单帧，w′ = w 和 w′ ≠ w | Jacobi vs `numpy.linalg.eigh`：随机矩阵、近简并矩阵、已经对角的矩阵；跨盒子的分子（链式接整体）；和 TorchForce 腿 double 对拍；和 `plumed driver` 对拍（沿用 `tests/plumed_driver` 里已有的参考，181） |
| R2 | `pathmsd` s / z（多帧） | 3 帧和 1 帧时的退化；帧顺序固定后结果逐位可复现 |
| R3 | 二级结构 optimal / simple（cv_kind 8 扩展：每段一个线程或一个 warp 做 30 原子 RMSD + Jacobi） | 和 TorchForce 腿对拍（DHFR，和 drmsd 那次用同一组段） |
| R4 | 5090 同卡计时：base / TorchForce 路径 A / MOLINK / openmm-plumed（1 / 16 线程），OPTIMAL RMSD 参照 11-07 的数据（TorchForce 路径 A +0.47 ms/步，PLUMED +0.15–0.17 ms/步） | 用 fulda 要用户点头（全局 §3） |

### 3.2 往大做：按 Atlas 扩展（用户 2026-11-10，原话见 §0）

**模块版本号（用户 2026-11-13："（版本号太快了。。。）要不是实在用小数点后第二位吧"）**：之后新增 CV / 功能升小数点后第二位（0.8.0 → 0.8.1 → 0.8.2 …），A4 因此是 0.8.1（开发时一度标为 0.9.0）。什么情况下升第一位，用户没说。

路线图：`spilopelia_GPU_CV_Atlas_2026-11-10.md`（项目根目录，作者不是本窗口）。它是**算法候选和优先级**，不是已实现清单；
CV / bias 的语义仍以 `docs/physics_contract.md` 为准，Atlas 里标 `NEW` 的 CV 每个都要先写 contract 再写代码（Atlas §2 末尾自己也这么写）。
每个模块的验证照 §3 的模板，另加 Atlas §6.1 的四层（CV 值、dCV/dx、E_bias、F_bias）和"不悄悄截断"。

Atlas v0.2 已在 2026-11-13 同步本地 0.8.0，保留 194 个候选与长期原语路线。

| 步 | 当前状态 | 证据／接续任务 |
|---|---|---|
| A1 hydration | 完成；0.5.0 起，0.6.1 性能修正 | `experiments/2026-11-10_molink_hydration/RESULTS.md`、`experiments/2026-11-10_molink_perf/RESULTS.md` |
| A2 groups / COMBINE | 完成；0.6.0 起 | `experiments/2026-11-10_molink_a2_groups/RESULTS.md` |
| A3 PATHMSD | 完成；0.8.0，正确性／路径 B／恢复／5090 计时 | `experiments/2026-11-11_molink_pathmsd/RESULTS.md`；**独立 driver 力对照 11-14 完成**（MOLINK 0.8.5 直接对 plumed driver，ala2 RMSD ×3 + PATHMSD s / z：坐标先舍入成 float32 后 E 9.1e-11、F ≤ 6.6e-6（float32 输出量级），`experiments/2026-11-14_molink_plumed_rmsd/RESULTS.md`） |
| A4 secondary OPTIMAL / SIMPLE | **2026-11-13 正确性完成**（用户选"A4 写代码"；模块 0.8.1：`ss_type`、单独的 `ssRmsdKernel`，DRMSD 的 ssKernel 不变；181 secondary 测试 7 passed、`tests/molink` 109 passed；**`build/molink/` 已换成 0.8.1**（用户"落盘"，默认路径 101 passed、8 skipped）；5090（用户"跑起来"）：alpha optimal / simple MOLINK +0.076 / +0.036 ms/步 vs TorchForce +0.485 / +0.294、PLUMED-16 +0.225 / +0.192；beta optimal（11,628 段）+0.298 vs +1.491、PLUMED-16 +0.447；DRMSD 对照与 11-07 一致；发现 DHFR 上续跑对所有后端都不逐位，原因未查；`experiments/2026-11-13_molink_ss_rmsd/RESULTS.md`） | 复用 MSD/Jacobi 原语；每段一个 32 线程 block |
| A5 neighbour engine | 底座接口与 hydration 消费者已实现；0.7.0 起 | `experiments/2026-11-11_molink_neighbor_hydration/RESULTS.md`；需要新底座构建，默认关；其他消费者不自动视为验收完成 |
| A6 Q4/Q6 + LOCAL | **Q4 / Q6 2026-11-13 正确性基本完成**（`docs/design_steinhardt.md`，S1 用户定 (b) 加权平均；TorchForce 腿 + 模块 0.8.2 cv_kind 13；CPU 15、PLUMED 对拍 3、MOLINK 16 个测试通过；整套 `tests/molink` 124 passed、1 个偶发失败（eABF 2D 续跑，单独 3/3 通过）；途中查出 OpenMM 建 Context 失败时漏显存，create-error 测试改在 Reference 上建；`build/molink/` 仍是 0.8.1；5090（全部对模式，DHFR）：q6 覆盖 500 / 2000 水氧 MOLINK +0.169 / +1.203 ms/步 vs TorchForce +1.409 / +32.71，q4 2000 水氧 × 1268 重原子 +0.621 vs +14.92；`experiments/2026-11-13_steinhardt/RESULTS.md`）；**11-13 晚：邻居表模式 + 性能修复完成，源码 0.8.3 = `build_v6`**（list == all 逐位；压紧 + l 模板化；fulda 整套 `tests/molink` 134 passed；5090 全部对 q6 500 / 2000 水氧、q4wp +0.045 / +0.149 / +0.080 ms/步；list 模式在这几例不更快，默认仍全部对；**`build/molink/` 已换成 0.8.3**（11-13 23:52，用户"可以"；默认路径 117 passed、17 skipped)）；**LOCAL_Q4 / Q6 11-14 正确性完成**（§6，S2 用户定 (c)；TorchForce 腿 + 模块 0.8.4 `build_v7`；CPU 15、PLUMED 2（Q_loc / s_i / E / F ≤ 4.4e-14 / – / 1.9e-12 / 4.0e-11）、MOLINK 11 个新测试；整套 `tests/molink` 145 passed；**`build/molink/` 已换成 0.8.4**（11-14 18:42，用户"可以"；默认路径 127 passed、18 skipped）；5090：local_q6 500 / 2000 水氧 MOLINK +0.075 / +0.264 ms/步 vs TorchForce +1.75 / +36.9；`experiments/2026-11-14_local_q/RESULTS.md`）；**0.8.5（`build_v8`，11-14，正确性）**：力每对只算一次（定点原子加）、LOCAL 邻居表；整套 145→148 passed；5090 全部对开销比 0.8.4 低 6–29 %（lq6 2000 水氧 +0.264→+0.220，全部 7023 水氧 +1.96→+1.45 ms/步）；LOCAL 邻居表在 500 / 2000 中心时更慢、7023 时快 3 %，默认全部对；**`build/molink/` 已换成 0.8.5**（11-14 19:36，用户"换到最新的"；默认路径 127 passed、21 skipped） | 冻结权重、归一化、零邻居与 LOCAL 定义；验证 angular VJP、旋转不变性和恢复 |
| E1 release / API / evidence | 当前收尾路线，见 Atlas §7 | 版本／构建／测试对应表、论文框架与待选应用、邻居模式入口、明确未覆盖组合；框架在 `paper/` |
| E2 shared execution / Graph | 条件性优化路线，尚未实施 | 先定位成本，再按 Atlas §5.4 对参数／表更新、邻居重建、重排和恢复做消融 |
| P2 / P3 | 长期候选 | PIV、eRMSD、SPRINT、fields、实验量、SOAP / ML，按实际需求选择 |

每项实现按同一验证模板推进；新科学定义先写 contract。计时使用现有授权的目标卡和 PLUMED 构建，不重编 PLUMED。
旧 TorchForce 水合数筛选方案仍挂起；MOLINK 的 A5 已按 11-10 / 11-11 授权完成，不再标为等待接口。
本次文档整理不授权新的代码实现、构建替换或占卡任务。

## 4. 不做 / 不变

- ML-CV（TorchScript 导出的模型）近期仍走 TorchForce，不改写成 CUDA。**远期目标（用户 2026-11-08："ML-CV → 等对面写完 jax 推理接口 怕不是 叫 对面接jax （写为远期目标）"）**：等 MOLINK 那边写完 JAX 推理接口，ML-CV 经由它接入；在那之前不写空实现（项目 CLAUDE.md："不为 JAX 或 `PythonTorchForce` 提前写空实现"）。
- 不改 molink 的运行时和 `abi.h`；需要的接口变化交给 molink 去做。
- 不删 TorchForce 腿，它仍是默认实现和所有对拍的参照。

## 5. 需要用户定的

| # | 问题 | 建议 |
|---|---|---|
| K1 | 选后端的键 | `run.force_backend: torch`（默认）/ `molink`；`molink` 时缺模块的 CV 种类直接报错，不悄悄退回 TorchForce |
| K2 | 路径 B 的表格插值语义（M2 开工前要定）。**用户 2026-11-05 定："走 a"** | (a) 和 OpenMM `Continuous*DFunction` 的样条完全一致：宿主按 OpenMM 的算法算样条系数，模块只做求值；两条腿的力在舍入级一致，现有的 MetaD / OPES / eABF 验证结果可以直接沿用。(b) 自己定义插值（例如三次 B 样条），要重新做一遍 FES 层面的验证。**建议 (a)** |
| K3 | 扩展顺序 | 已完成项见 §3.2；下一项 A4，A6 及后续族按科学需求与依赖选择 |

## 未完成的测量与边界

- **可挖（挂钩，用户 2026-11-14："可以了 就这样。。。 暂时不用查性能 往下推 。。。但是继续 给这个留一个挂钩 说这里可以挖"）**：Steinhardt 在大 N 上仍贵：0.8.5 local_q6 覆盖全部 7023 个水氧 +1.45 ms/步（5090，base 的 10 倍），没 profile；起点和候选方向见 `experiments/2026-11-14_local_q/RESULTS.md`"可挖"一节。
- RMSD OPTIMAL 比 SIMPLE 多出的约 33 µs 是否主要来自单线程 double Jacobi：有 nsys 归因候选，尚无单独消融。
- PATHMSD F>=100、更大原子组：尚未系统测量。多组点 angle / torsion、COMBINE 的 5090 计时 11-15 已做（MOLINK +0.008–0.015 ms/步，PLUMED-16 +0.15–0.17）。组点 / gyrate 的 5090 计时 11-14 已做（MOLINK +0.004–0.031 ms/步，TorchForce +0.26，PLUMED-16 +0.14–0.19；跨整个蛋白的 gyrh / dcomb 两例 PLUMED 的值和我们不同——11-15 查清是我们组的 PBC 规则（相对第一个原子）拆开了分子，用户选 "A" 改成 PLUMED 链式（模块 0.8.6 `build_v9`，三条腿一致）；`experiments/2026-11-14_molink_group_timing/RESULTS.md`）。
- hydration 邻居模式的交叉点只由 L=25/64/256 三档限定；小组略慢，未实现自动选择；邻居转换约 0.016–0.017 ms/步。
- `hydration_neighbor_list` 当前仅是低层 PathA/PathB 构造参数；`api.Job` 的 `run:` 没有对应配置项。E1 负责确定入口与身份／恢复语义后再实现。
- MOLINK 原生 CUDA Graph 的可捕获性、动态参数／表生效、重排／重建和完整 Job 收益：尚未验证。
- MOLINK 多 walker MetaD、独立 OPES runner，以及新 CV × eABF 等组合，只按具体已跑测试认定覆盖。
- 项目归档的性能对手为 openmm-plumed / TorchForce / 原生 OpenMM；PLUMED-JAX 的直接同机测量尚未归档。外部文献事实见论文路线文档的核对说明。
- K2=(a) 已实现并测过：2D 样条系数和 OpenMM 逐位一致，上传／系数计算的优化见 `experiments/2026-11-05_molink_table_commit/RESULTS.md`、`experiments/2026-11-05_spline_mt/RESULTS.md`，不再列为可行性待查。
