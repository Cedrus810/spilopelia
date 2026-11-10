# MOLINK 腿：CV / bias 写成 C ABI 模块，由 MOLINKForce 执行（设计，2026-11-05）

**状态**：方向由用户定了（见第 0 节）。**M1 已完成（2026-11-05，正确性；`experiments/2026-11-05_molink_m1/RESULTS.md`）**：`ost_geom_bias` 模块、`PathAMolink`、`run.force_backend`（K1 按建议实现）。同卡计时没做。**M2 已完成（2026-11-05，正确性；`experiments/2026-11-05_molink_m2/RESULTS.md`）**：K2 = (a)（用户"走 a"），`PathBMolink`（metad / opes_metad）、`PathBEABFMolink`（eABF 1D / 2D），模块 0.2.0；每步时间没测。**M3 第一个 CV（coordination / contacts）已完成（2026-11-07，正确性 + 5090 计时；`experiments/2026-11-07_molink_coordination/RESULTS.md`）**：模块 0.3.0，5090 上 1e5 对每步 +0.019 ms，和原生 CustomCVForce 同级；同时修了模块每个 Context 多占约 1.2 GB 显存的问题。**ALPHARMSD / ANTIBETARMSD（type drmsd）同日完成**（5090：ALPHARMSD +0.049 ms/步，ANTIBETARMSD 11,628 段 +0.139）；optimal / simple 未做（和 RMSD 一起）。RMSD 用户要换算法（2026-11-07："rmsd 我们要换算法。。。（这个不着急"）；**RMSD / PATHMSD 的方案见 §3.1（2026-11-08）。R1（rmsd optimal / simple）同日完成正确性**（模块 0.4.0，cv_kind 9；181：对 TorchForce double 在噪声界内、Jacobi 边界情形对 numpy SVD ≤ 1.4e-17、续跑逐位，`tests/molink` 47 passed；`experiments/2026-11-08_molink_rmsd/RESULTS.md`）；R4（5090，2026-11-08）：OPTIMAL RMSD 159 CA MOLINK +0.040 ms/步（TorchForce +0.474，PLUMED 1–16 线程 +0.15–0.17），1268 重原子 +0.077（TorchForce +0.954，PLUMED +0.17–0.18）；`build/molink/` 已换成 0.4.0（用户 2026-11-08 "好"，换后 `tests/molink` 47 passed）。**gyrate 同日完成正确性**（模块 0.4.1：作为参考为 0 的 MSD 条目，PBC 相对第一个原子；同一 RESULTS；`build/molink/` 已换成 0.4.1，换后 `tests/molink` 50 passed；5090 没测）。第 1–2 节是事实和架构；第 3 节是路线，M1 不需要用户另作决定，直接开工；第 5 节列出需要用户定的事。
设计稿 `OpenMM_ES_Plan_v0.3.md` 已同步修订：§0.1.1 加了记录，§7 加了 MOLINK 腿，§13 里"不为最简单的几何 CV 自研 CUDA 插件"一条作废。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `OpenMM_ES_Plan_v0.3.md`（全文，特别是 §0.1.1 最后一条、§4、§7、§13） | 设计基准和这次的修订 |
| `docs/physics_contract.md` §1–§5 | CV / bias / 时序的约定；MOLINK 腿必须和它一致 |
| `/home/ruigengji/molink/docs/ABI_MODULE_LOADER_DESIGN.md` §2.3–§2.10 | 模块接口：标准缓冲区、create JSON、create 失败原因、表格、CPU 中转 |
| `experiments/2026-11-03_molink_abi_align/RESULTS.md` | 第一个模块（φ/ψ）的写法、错误路径和对拍 |
| `experiments/2026-11-04_molink_vs_torch_5090/RESULTS.md` | 性能依据（只有 φ/ψ） |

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
- **模块放哪。** 源码放 `src/om_sampling/backends/molink/`（`.cu` + `manifest.yaml` + `build.sh`）；`.so` 编译到项目内的构建目录，不装进环境；Python 侧的组装器放 `runtime/molink_force.py`（`PathAMolink`、以后的 `PathBMolink`）。
- **全局参数名、顺序和 TorchForce 腿相同**（`<bias>_<kappa|at>_<cv>`），所以 umbrella 窗口、schedule（MOVINGRESTRAINT）、string 的中心下发都不用改。
- **精度**：坐标是 float32（ABI 约定），double 精度下也只有 float32 级。对拍按 mixed 精度的噪声尺度来定容差。

## 3. 路线（每一步：模块 + 对拍 + 同卡计时）

| 步 | 内容 | 覆盖的方法 | 需要用户另定？ |
|---|---|---|---|
| **M1** | 通用几何模块：CV = distance / angle / torsion / position（点 = 单个原子；周期体系的 CV 用 `box` 做最小镜像，和 contract §1 一致）；bias = harmonic / upper_wall / lower_wall（PLUMED RESTRAINT / UPPER_WALLS / LOWER_WALLS，exp / eps / offset 是常数，kappa / at 是全局参数）；`PathAMolink` 组装器；`run.force_backend` | umbrella（多窗口）、walls、MOVINGRESTRAINT 式的 schedule、restrained string（中心是全局参数） | 不需要（K1 的键名我先按建议写，你可以改） |
| M1b | 点 = 原子组（质心 / 几何中心）、COMBINE | 同上，更多 CV | 不需要 |
| **M2**（K2 = (a)，可行性已证：`experiments/2026-11-05_molink_m2_spline/RESULTS.md`） | 路径 B：模块里做 CV + 表格插值（1–3 维）；Python 侧 `PathBMolink`，表经 molink 的 `addTable` / `setTableValues` / `updateParametersInContext` 在段边界提交（lag 1 不变） | MetaD、WT-MetaD、OPES、eABF（1D / 2D，λ 虚拟粒子照旧）、多 walker | **要（K2：插值语义）** |
| M3 | 计算量大的 CV：coordination（上万对）、RMSD / PATHMSD、ALPHARMSD；每个都和 TorchForce、openmm-plumed 同卡计时 | 所有方法的更多 CV | 顺序要你定（K3），默认 coordination → RMSD → ALPHARMSD ；**coordination / contacts 2026-11-07 完成** |
| M3+（用户 2026-11-08："gyrate 做  hydration（水合数） 做"） | gyrate（contract §1.3，`docs/cv_gyrate_position_secondary.md`）；hydration（contract §1.4，`docs/cv_hydration.md`）；语义都照 TorchForce 腿 | 所有方法 | 不需要 |
| M4 | api 打通（`api.Job` 选后端，identity 里记后端）、文档、5090 上的性能账本 | 全部 | 不需要 |

**M3 / M3+ 剩余的顺序（Claude 定，2026-11-08）**：R1 rmsd 单帧 → gyrate → R2 pathmsd → hydration → R3 二级结构 optimal / simple → R4 5090 计时。gyrate 排在 R1 后面，是因为它和 msdKernel 共用"链式接整体 + 加权求中心 + 二阶矩"这几步；如果论文的应用体系定为 HSP90 水合数，hydration 提前。

### 每个模块的验证模板

1. 解析梯度 vs 有限差分（CPU，double）；
2. 和 numpy 参考（`cv/reference.py`、`bias/reference.py`）比 CV、能量、力；
3. 和 TorchForce 腿在同一组坐标上对拍（mixed / double；容差 = TorchForce 自己 mixed vs double 噪声的几倍，写明推法）；
4. 错误路径：每一条都核对报错信息，不只看返回码；
5. runner：strict 运行与崩溃续跑逐位一致（模块单线程、按固定顺序求和，应当是确定性的；要实测）；
6. 同卡、同一次运行的计时（base / 原生 / TorchForce / MOLINK / openmm-plumed），只有在 5090 / 4090 上的数才能下性能结论。

### 3.1 M3：RMSD / PATHMSD（方案，2026-11-08；用户"可以"同意写进方案，见 §0；没写代码）

**语义不变**：全部照 `docs/rmsd_path.md`（= PLUMED 2.10 `RMSD` / `PATHMSD`）：两套权重 w′（对齐）/ w（位移）各自归一；用 w′ 求中心；OPTIMAL 由 4×4 四元数矩阵最低特征值的特征向量给出 R，d² 用 R 直接重算（PLUMED 的 safe 模式）；SIMPLE 不旋转；PBC 按给定顺序链式接成整体；`SQUARED`；PATHMSD 的 s / z。`type` 必填，不支持 `NEIGH_SIZE` / `EPSILON`，退化的最低特征值不做特殊处理（和 PLUMED 一样）。

**求特征值的方法：4×4 cyclic Jacobi，float64，固定轮数，由一个线程做，嵌在归约 kernel 的末尾（"融合"）。**

| 候选 | 结论 | 理由 |
|---|---|---|
| QCP（Theobald：Newton 法求特征多项式最大根） | 不用 | 只给一个特征值；力要特征向量，伴随矩阵求法在两个特征值接近时不准；w′ ≠ w 的梯度用 PLUMED 的一阶微扰，要全部 4 对特征值和特征向量（`rmsd_path.md`，"gradient, w′ ≠ w"） |
| GPU-Q-J（Hung, Guerquin, Samudrala 2011） | 求解器就是 4×4 cyclic Jacobi，采用；它的并行布局（一个线程负责一对结构，批量上千对）不适用于 RMSD / PATHMSD | MD 每一步只有 1 个结构对 F 个参考（RMSD：F = 1；PATHMSD：几帧），耗时在 O(N) 的中心 / 协方差归约和力的回填，4×4 是常数级。**例外：二级结构的 optimal / simple**（每步几百到上万段，每段 30 个原子的小 RMSD）正好是这种批量情形，那里按"一个线程（或一个 warp）负责一段"的布局做 |
| 反复平方（TorchForce 腿 w′ = w 时用，`backends/torch/rmsd.py:5-8`，10-31 为减少 torch kernel 数而换） | MOLINK 里不用 | 换它的理由是 torch 里每次 Jacobi 旋转都要一串小 kernel；在 CUDA 的单线程里这个问题不存在。Jacobi 两种权重共用一条路径，也不会出现"能隙比接近 1 时收敛不了"的情况 |

轮数和 TorchForce 腿一样，用 `JACOBI_SWEEPS = 10`（依据见 `experiments/2026-10-19_rmsd_path`：非对角残差随轮数的变化）。

**kernel 布局**（和 0.3.0 的 pair / secondary 一样：固定的归约树、不用原子操作、scratch 在第一次 enqueue 时 cudaMalloc 一次、地址固定、不和主机同步）：

1. **msdKernel**：每个 (MSD 块, 参考帧) 一个 block，线程循环遍历原子：
   - (a) PBC 链式接整体 = 对 mic(x_{i+1} − x_i) 做块内前缀和（固定顺序的 scan）；
   - (b) 用 w′ 求中心；
   - (c) 求 rr01 = Σ w′_i (x_i − c′) ⊗ y_i（9 个和），由线程 0 组成 4×4 矩阵，做 Jacobi，得到 R（w′ ≠ w 时还保留全部特征对）；
   - (d) d² = Σ w_i |x_i − c′ − R y_i|² 直接求和（不用展开式，避免相消），同时把 ∂d²/∂x_i 写进 scratch。

   全程 float64（坐标按 ABI 是 float32，读进来后升精度）。参考帧和权重在 create 时上传到 device，形状固定。
2. **组合与回力**：每个 MSD 块由线程 0 按固定顺序算 PATHMSD 的 s / z（或者直接取 d / d²），再按现有的项（静态 bias / 路径 B 表 / eABF）得到 dE/dCV；然后每个原子一个线程，按固定的帧顺序累加 Σ_k (∂E/∂d_k) ∂d_k/∂x_i，不用原子操作。链式接整体只是按镜像平移（分段常数），导数直接穿过。w′ = w 时用 Hellmann–Feynman（R 视为常数）；w′ ≠ w 时用 PLUMED 的一阶微扰（`rmsd_path.md`）。
3. 新的 `cv_kind`（9 = MSD 块输出 d / d²，10 = PATHMSD s / z；编号以写代码时为准），配置键另起前缀（例如 `msd_*`）；没有这些键时，0.3.0 的配置不受影响（同 0.3.0 对 0.2.0 的做法）。

**步骤**（每一步都按 §3 的验证模板，另加下面列出的检查）：

| 步 | 内容 | 额外检查 |
|---|---|---|
| R1 | `rmsd` optimal / simple，单帧，w′ = w 和 w′ ≠ w | Jacobi vs `numpy.linalg.eigh`：随机矩阵、近简并矩阵、已经对角的矩阵；跨盒子的分子（链式接整体）；和 TorchForce 腿 double 对拍；和 `plumed driver` 对拍（沿用 `tests/plumed_driver` 里已有的参考，181） |
| R2 | `pathmsd` s / z（多帧） | 3 帧和 1 帧时的退化；帧顺序固定后结果逐位可复现 |
| R3 | 二级结构 optimal / simple（cv_kind 8 扩展：每段一个线程或一个 warp 做 30 原子 RMSD + Jacobi） | 和 TorchForce 腿对拍（DHFR，和 drmsd 那次用同一组段） |
| R4 | 5090 同卡计时：base / TorchForce 路径 A / MOLINK / openmm-plumed（1 / 16 线程），OPTIMAL RMSD 参照 11-07 的数据（TorchForce 路径 A +0.47 ms/步，PLUMED +0.15–0.17 ms/步） | 用 fulda 要用户点头（全局 §3） |

### 3.2 往大做：按 Atlas 扩展（用户 2026-11-10，原话见 §0）

路线图：`spilopelia_GPU_CV_Atlas_2026-11-10.md`（项目根目录，作者不是本窗口）。它是**算法候选和优先级**，不是已实现清单；
CV / bias 的语义仍以 `docs/physics_contract.md` 为准，Atlas 里标 `NEW` 的 CV 每个都要先写 contract 再写代码（Atlas §2 末尾自己也这么写）。
每个模块的验证照 §3 的模板，另加 Atlas §6.1 的四层（CV 值、dCV/dx、E_bias、F_bias）和"不悄悄截断"。

**Atlas 的基线比本地旧一天**：它核对的是 GitHub `main`（到 11-07 的实验记录），本地 11-08 已完成的 R1 rmsd（含 w′ ≠ w）和 gyrate 在 Atlas §0 里算作"native 尚无"。
所以 Atlas §7 的 P0-c（RMSD same + general weights）、P0-b 里的 gyration 已完成。

**顺序（Claude 定，2026-11-10；按 Atlas §7 / §10，去掉已完成的）**：

| 步 | 内容 | Atlas | 备注 |
|---|---|---|---|
| A1 | 原生 hydration：全部 W × L 对，一个 warp 一个溶剂原子，前缀积 / 后缀积直接求 ∂N/∂r²（不用 log / exp） | P0-a，§3.1 | 不做球形预筛 / 邻居表（STATUS #9 用户 11-02 挂起）；语义照 contract §1.4，和 TorchForce 腿对拍。**2026-11-10 正确性完成**（用户"同意"开工；模块 0.5.0，cv_kind 10，溶质 ≤ 256；181 `tests/molink` 62 passed；`build/molink/` 没换；5090（用户"去 fulda 测性能"）W = 7023：L = 25 MOLINK +0.070 ms/步 vs TorchForce +0.263，L = 64 +0.128 vs +0.317，L = 256 +0.482 vs +0.591；**0.6.1 性能修正（同日，跳过窗口外溶剂原子的第二遍、最小镜像乘倒数，数值不变）后 +0.025 / +0.041 / +0.138**（`experiments/2026-11-10_molink_perf/RESULTS.md`）；`experiments/2026-11-10_molink_hydration/RESULTS.md`） |
| A2 | 组点：COM / CENTER（= 原 M1b）、COMBINE | P0-b | **2026-11-10 正确性完成**（用户"A2  工作量大 开始"；模块 0.6.0：groupKernel / groupForceKernel、cv_kind 11；组点 ≤ 128、组原子数不限；181 `tests/molink` 77 个全过；`build/molink/` 仍是 0.5.0；`experiments/2026-11-10_molink_a2_groups/RESULTS.md`） |
| A3 | PATHMSD s / z（= 原 R2） | P1-a | |
| A4 | 二级结构 optimal / simple（= 原 R3） | P0-c 的下游 | |
| A5 | 邻居引擎（cell list，精确、不悄悄截断、溢出显式报错或回退） | P1-b，§3.2 | **交给 molink**：用户 2026-11-10 问"邻居表 我们是不是cuda graph逻辑 openmm 自己有邻居表不能通用吗"，Claude 答（MOLINK 模块没有 Graph 捕获；OpenMM 的 `NonbondedUtilities` 在平台内暴露 interacting tiles / atoms，但 MOLINK ABI 不传给模块）后，用户："已经丢给molink 那面了"。我们这边等 molink 的接口 |
| A6 | Q4 / Q6 + LOCAL 平均 | P1-c，§3.6 | 依赖 A5（等 molink） |
| 之后 | PIV、eRMSD、SPRINT（P2），孔道 / 空腔、实验量、SOAP / ML（P3） | §3.4–§3.5、§4 | 每项开工前单独写方案 |

每步做完都要 5090 同卡计时（R4 那套脚本），用 fulda 要用户点头。

## 4. 不做 / 不变

- ML-CV（TorchScript 导出的模型）近期仍走 TorchForce，不改写成 CUDA。**远期目标（用户 2026-11-08："ML-CV → 等对面写完 jax 推理接口 怕不是 叫 对面接jax （写为远期目标）"）**：等 MOLINK 那边写完 JAX 推理接口，ML-CV 经由它接入；在那之前不写空实现（项目 CLAUDE.md："不为 JAX 或 `PythonTorchForce` 提前写空实现"）。
- 不改 molink 的运行时和 `abi.h`；需要的接口变化交给 molink 去做。
- 不删 TorchForce 腿，它仍是默认实现和所有对拍的参照。

## 5. 需要用户定的

| # | 问题 | 建议 |
|---|---|---|
| K1 | 选后端的键 | `run.force_backend: torch`（默认）/ `molink`；`molink` 时缺模块的 CV 种类直接报错，不悄悄退回 TorchForce |
| K2 | 路径 B 的表格插值语义（M2 开工前要定）。**用户 2026-11-05 定："走 a"** | (a) 和 OpenMM `Continuous*DFunction` 的样条完全一致：宿主按 OpenMM 的算法算样条系数，模块只做求值；两条腿的力在舍入级一致，现有的 MetaD / OPES / eABF 验证结果可以直接沿用。(b) 自己定义插值（例如三次 B 样条），要重新做一遍 FES 层面的验证。**建议 (a)** |
| K3 | M3 的 CV 顺序 | coordination（上万对）→ RMSD / PATHMSD → ALPHARMSD。（2026-11-08：coordination、ALPHARMSD drmsd 已做完；剩下部分加上 gyrate / hydration 的顺序见 §3 表下） |

## 未确认（Claude 推断）

- 计算量大的 CV 上 MOLINK 是否同样领先：φ/ψ 的优势主要来自绕开 TorchForce 的插件底价；CV 本身变重以后，优势取决于手写 kernel 的质量，没有数据。
- 模块是否确定性：单线程、固定顺序求和的 φ/ψ 模块对同一输入逐位相同（11-02 实测）；多线程归约的模块（M3 的 coordination 之类）要专门设计成确定性的，否则 strict 续跑的逐位保证会丢。
- （2026-11-08，§3.1）用户 11-07 说的"换算法"，我理解为只改 MOLINK 腿的 RMSD 实现；TorchForce 腿（反复平方 / Jacobi）不动。用户没说过 TorchForce 腿要不要改。
- （2026-11-08，§3.1）"4×4 求特征值不是瓶颈"来自计算量分析和 coordination 模块的经验（1e5 对 +0.019 ms/步），没有实测；QCP 和 Jacobi 在这里的速度差也没测。
- （2026-11-08，§3.1）用户提到的 "Fused QCP / Jacobi" 没找到具体出处，方案按字面理解（协方差归约和求特征值放在同一个 kernel 里）。
- （2026-11-08，§3.1）一个 block 负责一个 (块, 帧)：原子数很大（例如几千个 CA）时一个 block 是否够用，没测；不够就把归约拆成两级（仍用固定的树），这样会多一个 kernel。
- （2026-11-10，§3.2）用户"我们往大做一做"，我理解为：Atlas 作为 MOLINK 腿的扩展路线图采用；v0.3 仍是设计基准，contract 仍管语义。用户没说 Atlas 是否取代 v0.3，也没说是否解除邻居表的挂起，A5 因此仍算挂起。
- （2026-11-10，§3.2）"压死 PLUMED-JAX"：项目里没有任何 PLUMED-JAX 的测量；要下这个结论，需要同一体系、同一张卡、同一个物理量（每步额外开销 / ns/day）的对照，PLUMED-JAX 不在任何环境里，Claude 不装包。
- K2 (a) 的可行性：OpenMM 的样条系数算法要读源码确认，宿主算系数再上传，每次提交的耗时没测。
  - **2026-11-05 晚补测（181，已核实，不再是推断）**：101×101 表一次提交 21.8 → 5.8 ms（改传 ndarray）→ 3.8 ms（2D 系数用 `ost_spline2d_mt`，与 OpenMM `create2DSpline` 逐位相同），TorchForce 路径 B 同表 5.8 ms。见 `experiments/2026-11-05_molink_table_commit/`、`experiments/2026-11-05_spline_mt/`。
