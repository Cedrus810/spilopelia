# Spilopelia 项目 TODO List

2026-12-07 精简：已完成项和已转入 [`docs/ROADMAP_v2_2026-11-29.md`](docs/ROADMAP_v2_2026-11-29.md) 的项各留一行；未完成项保留动机与完成标准。精简前全文：`docs/archive/TODOLIST_full_2026-12-07.md`。当前实现以 [STATUS](docs/STATUS.md)、源码和对应 RESULTS 为准。

下一轮建议见 [12-16 施工计划](docs/CONSTRUCTION_PLAN_2026-12-16.md)，H130–H153 待开工，优先高维 OPES 接入、重型 CV 计时和双向拉伸。

## 1215｜横向功能（用户 2026-12-15："我么们现在要横向做 做一大堆 往上堆一大堆功能 而不是 挨个打孔"；"这是今天和明天的工作内容"）

每项做到能用、有测试就换下一项；顺序由 Claude 定（不重编 MOLINK 模块、能在 181 上测的在前）。

- [x] **H1｜MTS**（12-15 做完：`run.mts_slow_every`，api.py；tests/api/test_mts.py 4 个，解析谐振 + 偏置下 k 2 的 ⟨x⟩ / 方差与理论一致；tests/api 35 passed）：`run.mts`，CV / 偏置力放慢力组，用 OpenMM `MTSLangevinIntegrator` 每 k 个内步算一次（2.0 Pillar 1.2）。
- [x] **H2｜冻结模型 CV**（12-15 做完：`kind: model`，参数 args / file / output / dtype；Torch `backends/torch/model_cv.py`，numpy 参考 `cv.reference.model_value`；终端 CV，嵌套与被派生 CV 引用都拒绝；MOLINK 按未知种类拒绝；tests/torch_backend/test_model_cv.py 4 个；torch_backend 82、spec 90、api 35 passed）：派生 CV `model`，对其他 CV 套一个 TorchScript 模型（2.0 Pillar 4.1 的 TorchForce 版；MOLINK 路径先明确拒绝）。
- [x] **H3｜新几何 CV**（12-15 做完两个：`displacement`（两点位移的 x/y/z 分量，PLUMED DISTANCE COMPONENTS）、`axis_projection`（proj / ext，PLUMED PROJECTION_ON_AXIS）；Torch + numpy 参考，TorchForce 腿；tests/torch_backend/test_vec_cvs.py 3 个；torch_backend 85、spec 90 passed。`dihcor` 没做）。
- [x] **H4｜分析工具**（12-15 做完伞形 MBAR：`python -m om_sampling.analysis.umbrella RUN_DIR... --cv x`，读各窗 config.resolved.yaml + colvar.dat，自洽 MBAR，F 与分块误差；tests/analysis/test_umbrella.py 2 个（精确双阱 6 种子无偏、api 三窗 CLI）；tests/analysis 10 passed。MetaD c(t) 重加权 12-15 也做完：`python -m om_sampling.analysis.metad_reweight RUN_DIR --cv x [--state ...]`，按 hill 沉积顺序重建 V(s,t)，Tiwary–Parrinello c(t)；tests/analysis/test_metad_reweight.py（解析双阱两种子，ΔG 在 4 个分块标准误内，F 在 3 kJ/mol 内）；tests/analysis 12 passed）。
- [x] **H5｜偏置阶梯副本交换**（12-15 做完单进程版 REUS：`python -m om_sampling.runtime.reus CONFIG OUTDIR`，`reus:` 块给窗口阶梯，K 个 Context 同一 System，相邻窗口 Metropolis 交换窗口参数，输出按窗拆好的 run 目录可直接 `analysis.umbrella`，能续跑（逐行一致）；tests/api/test_reus.py 2 个。多进程 / 多卡版要改 molink.runtime，没做）。
- [x] **H6｜TICA → 偏置**（12-15 做完离线版：`python -m om_sampling.analysis.tica RUN_DIR... --features ... --lag L`，输出可直接贴进下一个 config 的 `combine` CV（单位方差）+ 本征值 / 隐含时间尺度；tests/analysis/test_tica.py。运行中热切换没做）。
- [x] **H7｜漏斗约束 `funnel`**（12-15 做完：静态偏置，cvs (z, r)，锥 + 圆柱，kappa 为全局参数；Torch / numpy 参考 / opes_dg 静态能量；MOLINK 与 plumed_driver 明确拒绝；tests/torch_backend/test_funnel.py 3 个）。
- [x] **H8｜README 能力表**补上 12-15 新增各项。
- [x] **H9｜opes_dg 出 FES**（12-15：`--fes CV [--fes-bins --fes-range=lo,hi]`，每个 run 的 F 与 run 平均；test_opes_dg 解析双阱 30 bin 对照，tests/analysis 13 passed）。
- [x] **H10｜动力学分析**（12-16：`python -m om_sampling.analysis.kinetics RUN_DIR... --state A:.. --state B:..`，核到核分态、跃迁矩阵、往返、驻留时间、MFPT ± se；tests/analysis/test_kinetics.py 2 个（手算序列逐项、两态马尔可夫 MFPT 2.05 ± 0.06 vs 2.0））。
- [x] **H11｜infrequent MetaD 速率**（12-16：`analysis.imetad RUN_DIR... --to B:..`，τ_phys = Σ dt e^{βV}，截尾 MLE，KS 泊松检验；tests/analysis/test_imetad.py 3 个）。
- [x] **H12｜拉伸 MD 功 + Jarzynski**（12-16：`analysis.smd_work RUN_DIR...`，按 update_schedule 从 colvar 算分段常数协议的精确功，Jarzynski / 二阶累积量 / bootstrap se；tests/analysis/test_smd_work.py（谐振阱拖动 ΔF 2.04 ± 0.29 vs 1.667））。运行中写功要改 molink 运行层，没做。
- [x] **H13｜分块平均**（12-16：`analysis.blocks RUN_DIR --cv x [--weights none|static|opes]`，误差曲线 + 平台值 + 积分自相关时间；tests/analysis/test_blocks.py（AR(1) se 0.043 vs 0.039））。
- [x] **H14｜新 CV：`dipole`、`dihcor`**（12-16：dipole = PLUMED DIPOLE（中性化电荷、链式整体化，norm/x/y/z；电荷缺省由 PathABias 从 NonbondedForce 取）；dihcor = PLUMED DIHCOR（Σ ½(1+cos(φ−ψ))，每项 8 个原子）；Torch + numpy 参考，TorchForce 腿；tests/torch_backend/test_dipole.py 3 个、test_dihcor.py 2 个）。`puckering` 也做完（PLUMED PUCKERING：5 元环 phs/amp/Zx/Zy，6 元环 Cremer–Pople qx/qy/qz/phi/theta/amplitude；test_puckering.py 3 个）；torch_backend 96 passed。
- [x] **H15｜从轨迹建路径 CV**（12-16：`analysis.make_path RUN_DIR --args x,y --from A:.. --to B:..`，取第一次 A→B 的反应段，平滑、周期 CV 解包、按弧长等距重采样并重参数化，λ = 2.3 / 相邻 D，输出 cvpath s / z 两个 CV；tests/analysis/test_make_path.py）。
- [x] **H16｜二维自由能面**（12-16：`umbrella.fes_2d`；`analysis.umbrella --cv2`、`analysis.opes_dg --fes2 a,b`；tests/analysis/test_fes2d.py + test_umbrella 加 --cv2；tests/analysis 24 passed）。
- [x] **H17｜ABMD 棘轮偏置**（12-16：静态偏置 `abmd`（PLUMED ABMD：ρ = (s − at)²，ρ > ρmin 时 ½κ(ρ − ρmin)²）+ Sidecar 方法 `abmd` 在边界样本上维护 ρmin 并下发全局参数 `<bias>_rhomin_<cv>`（段内不变）；opes_dg / reus / smd_work / plumed_driver 明确拒绝；tests/torch_backend/test_abmd.py 3 个（api：最后 20% ⟨x⟩ 0.468，目标 0.5））。
- [x] **H18｜OPES flooding 的 excluded_region**（12-16：opes_metad `excluded_region: [[cv, lo, hi], ...]`，盒内样本整轮跳过（不沉积、不计数，同 PLUMED update() 提前返回；PLUMED 用一个 CV 的非零值，这里用盒子）；opes_explore 仍拒绝；tests/opes/test_opes_excluded_region.py）。
- [x] **H19｜REUS 多卡 / 并行副本**（12-16：`reus.devices` 把副本 k 放到 devices[k % n]，`reus.threads` 用线程池并行推进（OpenMM step 释放 GIL）；只在 CUDA / OpenCL 开（Reference / CPU 的 Langevin 随机数是进程级共享的）；test_reus 在 181 CUDA 上线程版与串行逐位相同）。
- [x] **H20｜回转张量形状 CV `gyration_shape`**（12-16：PLUMED GYRATION 的 TRACE / KAPPA2 / ASPHERICITY / ACYLINDRICITY / GTPC_1..3 / GYRATION_1..3；Torch 用 3×3 对称阵闭式本征值（不调 eigh，CUDA Graph 安全），numpy 参考用 eigvalsh；tests/torch_backend/test_gyration_shape.py 3 个）。
- [x] **H21｜committor 打靶**（12-16：`python -m om_sampling.runtime.committor CONFIG OUTDIR --shots N --A .. --B ..`，同一构型（loader 或 --pdb）出发 N 条无偏轨迹、新速度，判进 A / B，p_B ± 二项 se；CUDA 上可 --threads；tests/api/test_committor.py（双阱垒顶 p_B 0.55 ± 0.08，偏 A 侧 0.05））。
- [x] **H22｜单进程加权系综 WE**（12-16：`python -m om_sampling.runtime.we CONFIG OUTDIR`，沿一个 CV 分箱、Huber–Kim 分裂合并（权重守恒检查 1e-12）、到达 target 回收（稳态通量 → 速率）、State 拷贝做克隆、每轮 checkpoint 可续跑（积分器随机流续跑后重新开始，非逐位）；CUDA 上 threads；tests/api/test_we.py）。
- [x] **H23｜MSM**（12-16：`analysis.msm RUN_DIR... --cvs x --states N --lag L [--lags ..] [--grid]`，k-means 或一维网格离散、最大强连通集、可逆 MLE、平稳分布、隐含时间尺度（随 lag）、网格时的 F；tests/analysis/test_msm.py 3 个（已知 3 态链：π 误差 < 0.02，时间尺度 3–8 %））。
- [x] **H24｜恒力偏置 `linear`**（12-16：κ·d，PLUMED RESTRAINT KAPPA=0 SLOPE=κ；可 update_schedule；tests/torch_backend/test_linear.py）。
- [x] **H25｜`vector_angle` CV**（12-16：PLUMED ANGLE 4 原子形式，(b−a) 与 (d−c) 的夹角；test_vec_cvs 扩展）。
- [x] **H26｜MetaD sum_hills**（12-16：`analysis.sum_hills RUN_DIR`，F = −γ/(γ−1) V_final（非 WT：−V），网格与 Sidecar 相同；tests/analysis/test_sum_hills.py）。
- [x] **H27｜aimless shooting**（12-16：`runtime.aimless CONFIG OUTDIR --A .. --B ..`，两半路径 ±v、接受 A↔B、±dt 选下一打靶点；tests/api/test_aimless.py（双阱接受率 0.47，打靶点 ⟨|x|⟩ 0.087））。
- [x] **H28｜似然最大化反应坐标**（12-16：`analysis.lmax aimless.json --cvs a,b,..`，p_B = ½(1+erf(r))、r 为 CV 线性组合，单 CV 与组合按 BIC 排序；tests/analysis/test_lmax.py）。
- [x] **H29｜前向通量采样 FFS**（12-16：`runtime.ffs CONFIG OUTDIR --cv x --interfaces=..`，A 内长轨迹求 Φ₀（进 B 即退回最近 A 快照）、逐级试验沿用存储速度、k = Φ₀ ∏ P_i；tests/api/test_ffs.py 与 300k 步直接模拟的 MFPT 对照）。
- [x] **H30｜PCA**（12-16：`analysis.tica --method pca`，标准化特征的主成分，同样输出 combine CV；test_tica 加一例）。
- [x] **H31｜CV `dhenergy`**（12-16：PLUMED DHENERGY，Debye–Hückel 静电能，常数照 PLUMED；电荷缺省从 NonbondedForce 取；`tests/torch_backend/test_dhenergy.py`）。
- [x] **H32｜WHAM**（12-16：`analysis.umbrella --method wham`，分箱 WHAM，偏置只许作用在 --cv 上；合成双势阱上与精确值比，f_k 最大偏差 0.14 kJ/mol，主要是箱心取偏置的离散误差，测试容差含 0.5κ(h/2)² = 0.125）。
- [x] **H33｜温度副本交换 T-REMD**（12-16：`runtime.remd`，同 reus 的单进程多 Context 结构；交换后速度按 sqrt(T_new/T_old) 缩放；断点续跑逐行一致；谐振子各温度 <x²> 在 4 个块标准误内；`tests/api/test_remd.py`）。
- [x] **H34｜EDS 自适应线性偏置**（12-16：sidecar 方法 `eds`，PLUMED EDS 梯度下降形式（AdaGrad，收集一个 period 再线性 ramp）调 `linear` 偏置的 kappa 使 <s> 到 at；精确采样下尾段耦合 −4.076 vs 精确 −4（6 个种子 se 0.046）；api 端到端通过；`tests/opes/test_eds.py`）。
- [x] **H35｜静态网格偏置 `external`**（12-16：PLUMED EXTERNAL，1-D / 2-D 网格（inline values 或 .npy），Catmull-Rom 插值（C1），kappa 作缩放全局参数；TorchForce 腿；opes_dg / reus 的静态能量也认它；`tests/torch_backend/test_external.py`）。
- [x] **H36｜T-REMD 的 MBAR 分析**（12-16：`analysis.remd`，各温度槽 u_k = U/kT_k 做 MBAR，任意目标温度的 F(cv)；精确谐振子上 f_k 与 F 都在种子标准误内；`tests/analysis/test_remd_analysis.py`）。
- [x] **H37｜CV `cell`**（12-16：PLUMED VOLUME / CELL，盒子体积与各分量；只依赖盒子，经 MC 恒压器的能量差起作用；8 个自由粒子 + 1 bar 恒压器 + 体积谐振偏置，<V> 8.230 vs 精确 8.237（se 0.013）；`tests/torch_backend/test_cell.py`）。
- [x] **H38｜模拟回火 ST**（12-16：`runtime.st`，单副本温度阶梯，Park–Pande 在线权重或固定权重；断点续跑逐行一致；各温度 <x²> 在 4 个块标准误内；`tests/api/test_st.py`）。
- [x] **H39｜ST 的 MBAR 分析**（12-16：`analysis.remd` 也读 `runtime.st` 输出（按 slot 拆帧）；`test_remd_analysis.py::test_cli_on_st_run`）。
- [x] **H40｜CV `plane_distance`**（12-16：点到三点平面的有符号 / 绝对距离；`test_vec_cvs.py` 加闭式与 torch/numpy/FD）。
- [x] **H41｜MSM 平均首达时间**（12-16：`analysis.msm --A/--B`，按微态中心落在盒子里定义两组，线性方程求 MFPT 与速率；精确链上与 Monte Carlo 一致（200.0 vs 202.5±4.0 步）；`test_msm.py`）。
- [x] **H42｜REST2 溶质回火副本交换**（12-16：`runtime.rest2`，NonbondedForce 粒子 / 例外参数偏移 + 二面角移入 CustomTorsionForce 按 λ / √λ 缩放；ala2 上 λ=0.6 能量与手工缩放逐位相同（色散校正关闭时；开着时 OpenMM 偏移体系的长程校正差 0.88 kJ/mol，定盒下每窗常数、交换时相消，已写进文档）；三窗续跑逐行一致；`tests/api/test_rest2.py`，Reference 上约 2.5 分钟）。
- [x] **H43｜CV `native_q`**（12-16：Best–Hummer 天然接触分数 Q，`cv.native.native_pairs` 从参考结构取重原子对；`tests/torch_backend/test_native_q.py`）。
- [x] **H44｜GaMD**（12-16：`runtime.gamd`（CustomIntegrator Langevin middle，total / dihedral boost，lower / upper 阈值，统计取自常规 MD 段）+ `analysis.gamd`（exp / 二阶累积量重加权）；双势阱上 exp 重加权的 F 与按箱积分的精确值在 4 个块标准误内（最大偏差 0.27，se 0.26）；断点续跑一致；ala2 二面角 boost 能跑；`tests/api/test_gamd.py`）。
- [x] **H45｜Crooks–BAR**（12-16：`analysis.smd_work --reverse`，正反向 SMD 末功的 Bennett 接受比估计 + bootstrap；高斯 Crooks 功分布上 5.153±0.083 vs 5；拖动陷阱端到端 1.93±0.25 vs 1.667；`test_smd_work.py`）。
- [x] **H46｜Hummer–Szabo PMF**（12-16：`analysis.smd_work --pmf CV`，由拉伸功得到沿 CV 的无偏 PMF，bootstrap se（对齐偏移后）；8 次拖动陷阱上 10 个箱与按箱积分的精确 0.5 kx x² 在 4 se 内（最大偏差 0.43，se 最大 0.31）；`test_smd_work.py`）。
- [x] **H47｜通用 Hamiltonian 副本交换 HREX**（12-16：`runtime.hrex`，窗口 = 任意全局参数组，按总能量差交换；与 reus 等价设置下交换历史与 CV 行完全相同；续跑一致；`tests/api/test_hrex.py`）。
- [x] **H48｜HREX 全窗口能量 + MBAR**（12-16：`hrex.energies: true` 每行记录各窗口能量，`analysis.hrex` 对任意 Hamiltonian 阶梯做 MBAR；偏置窗口上与只用偏置能的 MBAR 相差 3e-13；`test_hrex.py`）。
- [x] **H49｜新 CV / 偏置的 CUDA Graphs 核对**（12-16：12-15/16 新加的 11 种 CV + linear / external 偏置一起放进一个 TorchForce，181 的 2080 Ti 上 CUDA（double）+ cuda_graphs 与 Reference 比：能量相对差 4e-16，力 6e-13；`tests/torch_backend/test_new_kinds_cuda.py`）。
- [x] **H50｜CV `cylinder_count`**（12-16：两点轴线圆柱内原子的光滑计数（孔道 / 通道占据，ROADMAP v2.0 B 水桥方向的最小件）；`tests/torch_backend/test_cylinder_count.py`）。
- [x] **H51｜CV `bridge`**（12-16：PLUMED BRIDGE 水桥计数 Σ_a Σ_b Σ_k s_A s_B，按 Σ_k(Σ_a s_A)(Σ_b s_B) 计算；`tests/torch_backend/test_bridge.py`，也进了 CUDA Graphs 核对）。
- [x] **H52｜体系准备 `runtime.prep`**（12-16：最小化 → NVT 分段升温 → 带重原子 / 主链位置约束的 NPT → 分段撤约束 → 可选无约束段；输出 system.xml + final.pdb 直接给 `openmm_xml` loader；ala2 上各段能量 / 体积记录，产物能载入并跑；`tests/api/test_prep.py`，Reference 约 1 分钟）。
- [x] **H53｜事后 CV 计算 `analysis.driver`**（12-16：对任意 MDTraj 可读轨迹按 config 计算 CV 与静态偏置能（本项目的 `plumed driver`）；ala2 DCD 上与运行时读出差 1.9e-6（float32 坐标舍入）；`tests/analysis/test_driver.py`）。
- [x] **H54｜PCCA+ 宏态**（12-16：`analysis.msm --macro n`，内单纯形初值的 PCCA+ 隶属度、硬划分、宏态概率与粗粒化转移矩阵；双块亚稳链正确分块；`test_msm.py`）。
- [x] **H55｜统计非效率与去相关抽样**（12-16：`analysis.umbrella --subsample`，Chodera 2007 的 g，各窗按 ceil(g) 抽稀；AR(1) φ=0.9 上 g = 19.15±0.41 vs 19；`test_umbrella.py`）。
- [x] **H56｜CV `point_distance`**（12-16：点到空间固定点的距离 / 分量（PLUMED FIXEDATOM + DISTANCE）；`tests/torch_backend/test_point_distance.py`，也进了 CUDA Graphs 核对）。
- [x] **H57｜Kish 有效样本数**（12-16：umbrella（MBAR）/ remd / hrex / gamd 的输出加 `n_eff`；`test_umbrella.py::test_kish`）。
- [x] **H58｜冻结 MetaD 偏置**（12-16：`analysis.sum_hills --external v.npy` 导出最终偏置为 `external` 网格并给出偏置条目；重新施加后在每个节点与网格值一致；`test_sum_hills.py`）。
- [x] **H59｜两态 ΔG（umbrella / remd / hrex）**（12-16：`--state A --state B`，用无偏 / 目标窗口权重算 ΔG 与块误差，约定同 opes_dg；精确谐振子上 −2.341±0.029 vs −2.344；`test_remd_analysis.py`、`test_umbrella.py`）。
- [x] **H60｜hrex / rest2 多卡 / 多线程**（12-16：`devices` / `threads` 同 reus；181 CUDA 上 hrex 串行与 3 线程逐行一致；rest2 在 ala2 PME 上 CUDA 力本身跨运行不逐位可复现（原子累加，10 步后差 1e-10 rad），只核对多线程能跑完；`test_hrex.py::test_threads_equal_serial`）。
- [x] **H61｜炼金术解耦阶梯**（12-16：`runtime.alchemy`，配体电荷按 λ_elec（参数偏移）、配体–环境 LJ 换 Beutler 软核按 λ_vdw，分子内相互作用补成 exception 保持完整；跑法即 hrex（energies），`analysis.hrex` 出 f_k；ala2 无截断下全耦合能量与原体系相对差 6.7e-15、全解耦时刚性平移配体能量不变；PME 三窗能跑通；`tests/api/test_alchemy.py`）。
- [x] **H62｜f_k 块误差**（12-16：umbrella（MBAR / WHAM）/ remd / hrex 输出 `f_k_err`；测试里核对形状与正值）。
- [x] **H63｜Boresch 限制解析项**（12-16：`analysis.boresch`，从 config 的六个谐振偏置算 Boresch 2003 标准态释放项；与直接积分差 0.003 kJ/mol；`tests/analysis/test_boresch.py`）。
- [x] **H64｜多帧 committor 与 pB 直方图**（12-16：`runtime.committor --frames-npy / --traj`，每帧一组 shots，汇总 pB 均值 / 标准差 / 直方图与理想 RC 的二项展宽（Peters pB 检验）；双势阱三帧 pB 0.05 / 0.55 / 0.925；`test_committor.py`）。
- [x] **H65｜按 CV 盒子取帧**（12-16：`analysis.select_frames`，从 run 的 DCD + colvar 挑 CV 落在盒子里的帧，存 frames.npy / boxes.npy 给 `committor --frames-npy --boxes-npy`；ala2 上取出的帧重算 phi 与 colvar 一致；`tests/analysis/test_select_frames.py`）。
- [x] **H66｜umbrella 收敛曲线**（12-16：`--convergence n`，各窗前 k/n 数据重算 F 与全量 F 的最大差；`test_umbrella.py`）。
- [x] **H67｜漏斗标准结合自由能**（12-16：`analysis.funnel_dg`，由沿漏斗轴的 W(z) 与 R_cyl 算 K_b 与 ΔG0（Limongelli 2013）；方阱闭式与高斯阱积分核对；`tests/analysis/test_funnel_dg.py`）。
- [x] **H68｜CV `plane_angle`**（12-16：两平面法向夹角，angle / acute（无向平面，芳环堆积）；`test_vec_cvs.py` 闭式 + torch/numpy/FD，也进了 CUDA Graphs 核对）。
- [x] **H69｜冻结 OPES 偏置**（12-16：`analysis.opes_export`，最终 OPES 偏置在网格节点上求值存成 `external` 偏置；节点处与 final_bias 差 ≤ 4e-14（1-D 与含周期轴的 2-D）；`test_opes_dg.py::test_opes_export`）。
- [x] **H70｜WE 分析**（12-16：`analysis.we`，速率 + 块误差 + 累积平均曲线，稳态各箱概率与 −kT ln P；`tests/analysis/test_we_analysis.py`）。
- [x] **H71｜CV `contactmap_dist`**（12-16：PLUMED CONTACTMAP CMDIST，Σ w (s_ij − ref)²，参考可给开关值或距离；独立 kind 不碰 contacts 的 MOLINK / PLUMED 路径；`tests/torch_backend/test_contactmap_dist.py`，也进了 CUDA Graphs 核对）。
- [x] **H72｜remd / hrex 二维 F**（12-16：`--cv2`，同一权重的 F(cv, cv2)；对 cv2 边缘化与一维 F 相差 < 1e-9；`test_remd_analysis.py::test_cv2_marginal`）。
- [x] **H73｜静态偏置 `flat_bottom`**（12-16：平底谐振 0.5k(|d|−w)²，与一对 UPPER/LOWER_WALLS 逐点相同；TorchScript 与参考 / FD 一致，opes_dg 静态能量也认它；`tests/torch_backend/test_flat_bottom.py`）。
- [x] **H74｜两态跃迁统计**（12-16：`analysis.transitions`，最后访问状态（core-set）规则计跃迁、驻留时间、速率与 Poisson 误差；已知速率跳跃过程上 k_AB 0.0198±0.0006 vs 0.02、k_BA 0.0499±0.0015 vs 0.05；`tests/analysis/test_transitions.py`）。
- [x] **H75｜阶梯简写**（12-16：`remd.temperatures: {min, max, n}` 几何温度阶梯，`reus.at: {start, stop, num}` 等距窗口；`test_remd.py::test_ladders`）。
- [x] **H76｜跨模块示例：水桥 → 冻结模型 CV → OPES → 续跑**（12-16：ROADMAP §4 的最小版本，ala2 上 `bridge` + trig + `model` CV + OPES（Sidecar）+ 断点续跑；顺带修了一个真问题：path B（MetaD / OPES 的 CustomCVForce）给 `model` CV 建 CVSet 时没带上其参数 CV，以 model CV 为偏置变量会 KeyError——`_cv_torchforce` 现在对 model 也取依赖闭包；续跑与直跑差 2e-13（OPES 表从状态重建的末位舍入）；`tests/api/test_crossmodule_bridge_model_opes.py`）。
- [x] **H77｜新 CV 走 path B 的冒烟**（12-16：12-15/16 新加的 15 种 CV 各作一次 MetaD（CustomCVForce + 单 CV TorchForce）的偏置变量，ala2 PME Reference 20 步，全部能建、能跑、CV 有限；`tests/api/test_new_kinds_pathb.py`，约 1 分钟）。
- [x] **H78｜F 曲线比较**（12-16：`analysis.fes_compare`，两条一维 F 插值到公共箱、拟合偏移后给 RMSD / 最大差，有误差时给 z 与 χ²/dof；`tests/analysis/test_fes_compare.py`）。
- [x] **H79｜工具总览入口**（12-16：`python -m om_sampling [runtime|analysis|diagnostics]` 用 ast 读各模块 docstring 首行列出所有命令行工具，不导入 torch / OpenMM；`tests/analysis/test_entry.py`）。
- [x] **H80｜TICA 时间尺度随 lag**（12-16：`analysis.tica --lags`，各 lag 的隐含时间尺度；AR(1) 慢分量 4.8 ps 左右在 lag 5–40 上平（真值 4 ps，8000 行的统计误差内）；`test_tica.py::test_timescales_vs_lag`）。
- [x] **H81｜新 CV path B 冒烟上 GPU**（12-16：H77 的 15 种 CV 在 181 的 CUDA（mixed，cuda_graphs 开）上各作 MetaD 的 CV 跑 20 步，全部通过；`test_new_kinds_pathb.py -k CUDA`，约 2 分钟）。
- [x] **H82｜作业前检查 `runtime.check`**（12-16：CPU 上建体系与 CV、初始构型的 CV 值、静态偏置能、表偏置 CV 是否在网格内（不在则退出码 1），不步进、不起 Sidecar；`tests/api/test_check.py`）。
- [x] **H83｜`runtime.check --gpu`**（12-16：任意 config 的 path A 力在 CUDA（运行精度、CUDA Graphs）与 Reference 上的能量 / 力相对差，只报告；ala2 mixed 下能量 1.9e-6、力 8.9e-6；`test_check.py::test_check_gpu`）。
- [x] **H84｜`sel:` 原子选择**（12-16：`"sel:resname=HOH name=O"`、`"sel:resid=0-2 heavy"` 等（resname / name / resid / index / element，heavy / water / not_water / protein）；组内展开、扁平原子列表 CV（gyrate / gyration_shape / dipole / puckering）整体接收；`tests/spec/test_selection_sel.py`）。
- [x] **H85｜rest2 / alchemy 接受 `sel:`**（12-16：`solute_atoms` / `ligand_atoms` 可写选择串；`test_selection_sel.py::test_rest2_alchemy_sel`）。
- [x] **H86｜prep 约束原子用 `sel:`**（12-16：`prep.restrain: "sel:..."`；`test_selection_sel.py::test_prep_restrain_sel`）。
- [x] **H87｜接触频率与接触 CV 生成**（12-16：`analysis.contact_freq`，两 `sel:` 选择间原子对在轨迹上的接触频率，频率落在区间内的对直接给出 `contactmap_dist` 条目；`tests/analysis/test_contact_freq.py`）。
- [x] **H88｜特征 CV 生成**（12-16：`analysis.make_features PDB`，骨架 φ/ψ（可选 χ1）及其 cos/sin 嵌入的 `cvs:` YAML 与特征名，供 TICA / PCA / MSM；`tests/analysis/test_make_features.py`）。
- [x] **H89｜CV `hbond_count`**（12-16：光滑氢键计数 Σ s(r_HA)·σ((θ_DHA−θ0)/w)，受体可用 `sel:`；torch/numpy/FD 一致，进了 CUDA Graphs 核对与 path B 冒烟（Reference + CUDA）；顺带把 resolve 的越界检查改成递归展平（嵌套原子元组）；`tests/torch_backend/test_hbond_count.py`）。
- [x] **H90｜msm / tica 直接读 colvar 文件**（12-16：输入可为 `analysis.driver` 之类的 colvar 文件，`--dt-ps` 给行间隔，tica 可选 `--config`；与读 run 目录结果一致；`test_msm.py::test_colvar_file_input`）。
- [x] **H91｜loader `forcefield`**（12-16：`system: {loader: forcefield, pdb, forcefield: [amber14-all.xml, amber14/tip3p.xml], ...}` 用 OpenMM ForceField 从准备好的 PDB 建体系；ala2 PDB + amber14 能建能跑；`tests/api/test_forcefield_loader.py`）。
- [x] **H92｜从原始 PDB 建体系 `runtime.build`**（12-16：Modeller 可选加氢、溶剂盒（padding / 固定盒）、中和 + 离子强度，输出 solvated.pdb + system.xml 给 openmm_xml loader / prep；Modeller 放离子用 Python random，已按 `--seed` 设种子使构建可复现；ala2 溶质 → 2.5 nm 盒 475 水 + NaCl，载入能跑；`tests/api/test_build.py`）。
- [x] **H93｜副本交换混合诊断**（12-16：`analysis.rex_mixing`，读 replica_windows / replica_temps：端到端行程、往返时间、各窗口占比、相邻对交换次数、平坦度；`tests/analysis/test_rex_mixing.py`）。
- [x] **H94｜ST 的混合诊断**（12-16：`rex_mixing` 读 runtime.st 的 colvar slot 列，作单副本温度行走；`test_rex_mixing.py::test_st_colvar`）。
- [x] **H95｜按 Force 分解势能**（12-16：`runtime.energy_decomp`，每个 Force（含路径 A 偏置的 TorchForce）一个 force group，loader 位置或轨迹各帧的分项能量；各项之和等于总能；`tests/api/test_energy_decomp.py`）。
- [x] **H96｜RMSD 聚类**（12-16：`analysis.cluster`，GROMOS 算法，`sel:` 选原子，输出簇大小、中心帧 PDB 与逐帧归属；两种形状的随机取向轨迹正确分成 12 / 8；`tests/analysis/test_cluster.py`）。
- [x] **H97｜结构时间序列**（12-16：`analysis.structure`，`sel:` 选原子，输出 RMSD(t)（对参考结构或第 1 帧）、逐原子 / 逐残基 RMSF、Rg(t)；20 原子刚体随机取向、第 3 号原子奇数帧位移：RMSF 与独立 numpy Kabsch 对照差 < 1e-4 nm（float32），偶数帧 RMSD < 1e-3（实测 float32 自身 RMSD 3.1e-4）；`tests/analysis/test_structure.py`）。
- [x] **H98｜CV `parabetarmsd`**（12-16：PLUMED PARABETARMSD，平行 β 两条三残基链，链内段 / 链间段按 ParabetaRMSD.cpp 循环原样，两个参考结构逐段取较小 RMSD（LOWEST），链平移、strands_cutoff 同 antibeta；TorchScript 对 numpy 2.2e-16，float32 6e-8，autograd 对有限差分 ≤ 4.4e-7；对 `plumed driver` PARABETARMSD 三种 type 差 ≤ 1.7e-16，能量 / 力同测；加进 `tests/protein_case.py` 测试组，`test_gyrate_position_ss.py` + `test_gyrate_position_ss_plumed.py` + `spec/test_cv_gyrate_position_ss.py` 28 passed；MOLINK 不支持，走 TorchForce）。
- [x] **H99｜氢键占有率**（12-16：`analysis.hbonds`，Baker–Hubbard 判据（H…A < 0.25 nm、∠D‑H…A > 120°，MDTraj 默认），`--sel` / `--sel2` 限定供体 / 受体（给 `--sel2` 时两个方向都算），输出每条氢键占有率与逐帧氢键数；两分子按帧设几何（成键 / 太远 / 弯曲）：占有率正好 0.6，逐帧计数和反向都对；`tests/analysis/test_hbonds.py`）。
- [x] **H100｜SASA 与 DSSP**（12-16：`analysis.structure --sasa --dssp`；SASA 用 MDTraj Shrake–Rupley（探针 0.14 nm，960 点），只在选中原子内部计算，输出每帧总量和逐残基均值；DSSP 用 MDTraj 简化码 H / E / C，输出逐残基各类占比；两个孤立碳原子的 SASA 与 4π(0.31)² 的相对差 < 1e-5，PTP1B 起始结构的 DSSP 与直接调用 MDTraj 的结果一致；`tests/analysis/test_structure.py` 3 passed）。
- [x] **H101｜Cartesian PCA：CV `pca_projection` + `analysis.cart_pca`**（12-16：CV 取最优叠合（均匀权重）后位移在本征向量上的投影，思路同 PLUMED PCAVARS，未与 PLUMED 对照；旋转求导用四元数本征向量的一阶微扰（同 rmsd align≠displace），用 Jacobi 不用 eigh，可以用 CUDA Graphs；torch 对 numpy Kabsch-SVD 2.3e-16，刚体不变性 6e-16，autograd 对有限差分 8.1e-10；`cart_pca` 迭代求平均结构、本征向量、各帧投影，写出 npz，CV 用 `file` + `component` 读取；合成轨迹上 PC1 与给定模式 |cos| 0.9999，CV 对存储的投影 7.9e-16；181 上 CUDA + graphs 对 Reference 能量相对差 0、力 1.9e-13；作为 path B MetaD CV 在 ala2 上 Reference / CUDA 都跑通；`tests/torch_backend/test_pca_projection.py`、`tests/analysis/test_cart_pca.py`、`test_new_kinds_cuda.py`、`api/test_new_kinds_pathb.py -k pca_projection`）。
- [x] **H102｜CV `min_distance`**（12-16：PLUMED `DISTANCES GROUPA= GROUPB=` 加 `MIN` / `ALT_MIN` / `MAX={BETA=}`，公式照 MultiColvarShortcuts，log-sum-exp 做平移不溢出（β 1e3 有限，且落在 [β/(β/r_min+log n), r_min] 内）；torch 对 numpy 1.2e-16，autograd 对有限差分 6.7e-10；对 `plumed driver` 三种归约 CV 差 1.6e-14，谐振约束的能量 6.1e-14、力 3.0e-13；CUDA + graphs 对 Reference 力 1.9e-13；ala2 上作 path B MetaD CV 在 Reference / CUDA 都跑通；`tests/torch_backend/test_min_distance.py`、`tests/plumed_driver/test_min_distance_plumed.py`）。
- [x] **H103｜模拟退火 `runtime.anneal`**（12-16：`anneal: {points: [[step, K], ...], cycles, scale_velocities}`，温度在相邻点之间线性插值、按周期重复，每个 segment 开头设积分器温度；输出 colvar 带 T 列，另存最低能量帧和末帧 PDB，可续跑；谐振子 300 K / 600 K 两段平台上 ⟨x²⟩ 与 kT/kx 的偏差在 4 倍块标准误以内（0.0598 对 0.0624、0.127 对 0.125），T 列等于调度值，一次跑完与中断续跑逐行一致；`tests/api/test_anneal.py`）。
- [x] **H104｜过渡路径采样 `runtime.tps`**（12-16：双向 shooting、路径长度可变，shooting 帧在路径内部帧里均匀抽，每次重新抽速度，接受条件是两半分别落进 A 和 B 且均匀随机数 < min(1, n_old/n_new)；初始反应路径从起点 shooting 得到；输出 tps.json、各条接受路径的 CV 行 paths.dat，checkpoint 存当前路径、两个 Context 的 OpenMM checkpoint（含积分器噪声状态）和 RNG，逐 trial 续跑；双势阱 40 个 trial：接受 6 条（0.15），每条路径都是 A→B 且内部帧都在 A、B 之外，内部帧 ⟨x⟩ = −0.009（对称），一次跑完与 20 + 续跑的日志和路径完全一致；`tests/api/test_tps.py`）。
- [x] **H105｜MSM Chapman–Kolmogorov 检验**（12-16：`msm --macro n --ck K`，k = 1..K 时在宏状态上比较 p₀Tᵏ 的预测值和直接数 kτ 计数得到的估计值，并给出计数便于算二项误差；已知 3 态 Markov 链（grid、3 个宏状态）上最大偏差为 0.57 个标准误（标准误按 n/(kτ) 个独立窗口算），两边每行和都为 1；`tests/analysis/test_msm.py` 9 passed）。
- [x] **H106｜三维密度图 `analysis.density`**（12-16：`--sel` 选中原子（如水 O）先按格点中心取最小像，再按 `--align` 原子做最优叠合，在立方格点上做直方图，输出 OpenDX（Å，z 最快）和 json，可选给出对体相密度的比值；合成测试：刚体随机转动 + 平移，水在奇数帧被平移一个盒长，所有帧都落进第 0 帧那个体素，密度正好是 1/间距³，其余为 0，积分为每帧 1 个原子，DX 读回一致；`tests/analysis/test_density.py`）。
- [x] **H107｜OPES `calc_work`**（12-16：PLUMED OPES_METAD CALC_WORK，每次沉积时把沉积点处 V_new(s) − V_old(s) 累加，按 walker 分开记；和 PLUMED 一样不写进 state，重启从 0 开始；写进沉积诊断 `last` 和 results log 的 summary；与 `plumed driver` 回放的 `work` 分量逐次对比：1 维周期最大差 2.0e-13、2 维非周期最大差 8.0e-13，容差取反序求和舍入噪声的 10 倍；`tests/opes/test_opes_calc_work.py` 3 passed；spec 里 OPES 的“不支持”说明顺带更新（EXCLUDED_REGION 已于 H18 支持））。
- [x] **H108｜OPES `extra_bias`**（12-16：PLUMED EXTRA_BIAS，列出同一 config 中的静态偏置（不能带 update_schedule），按样本 CV 值用 `bias.reference.energy` 算出能量（kappa / at 取 spec 值），加进每次沉积的 log-weight；与 `plumed driver` 回放（READ 的 CV 上加 RESTRAINT / UPPER_WALLS / LOWER_WALLS，再写 EXTRA_BIAS）逐核对比 height、logweight、V(s_k)：最大差 1.8e-11，约为容差的 1/12；容差取两种只改舍入的实现（核求和反序、额外能量换运算顺序）的噪声 ×10；不加 extra_bias 的对照差 10–84；非静态偏置会被拒绝；ala2 上 path A harmonic + path B OPES（extra_bias + calc_work）端到端跑通，results log 里有 work；`tests/opes/test_opes_extra_bias.py` 4 passed，`test_opes_replay.py` + `test_opes_calc_work.py` 12 passed）。
- [x] **H109｜MetaD `calc_rct`**（12-16：PLUMED METAD CALC_RCT / RCT_USTRIDE，在全部格点上算 c(t) = kT·ln(Z₀/Z_V) + V_max（非 WT 时指数取 V/kT 和 0），沉积后在 pace×rct_ustride 的整数倍步上更新，重启时也重算，写进 results log 的 summary；与 `plumed driver` 回放逐样本对比：WT 1D、WT 2D、非 WT、ustride 3 四种配置最大差 2.4e-13，推导出的舍入界为 3–5e-11（节点误差乘 (γ+1)/(γ−1)，加两次求和的 4N·eps·kT）；ustride 3 时更新了 99 次；`metad_replay` 的 bias 列改按列号取（rct 列放在它后面），`test_metad_grid.py` 与 `test_metad_nonperiodic.py` 28 passed；`tests/metad/test_metad_calc_rct.py` 4 passed）。
- [x] **H110｜按 CV 状态停跑 `runtime.until`**（12-16：通过正常的续跑路径分 chunk 跑 `Job.run`，每段结束后检查新写出的 colvar 行，第一次进入状态框就写 stop.json（step、时间、CV、超出的步数）并停；到 max-steps 还没进入则 reached=false；重跑直接返回已有结果；只支持单 walker（runner 在 molink 里，`run()` 结束会 close，所以在外面套一层，不改 molink）；双势阱无偏 MD：第 5360 步首次到达 B，分段跑出的 colvar 与一次跑到同样长度的逐行一致，超出步数 < 一个 chunk；`tests/api/test_until.py`）。
- [x] **H111｜`until --replicas K`**（12-16：K 个独立副本依次跑，seed = run.seed + k×stride，目录为 OUTDIR/rep<k>，until.json 汇总到达步数和时间，重跑时接着跑没完成的副本；副本目录可直接作为 `analysis.imetad` 的 RUN_DIR；双势阱 4 个副本都到达，首达步数各不相同（5360 / 970 / 810 / 6120），副本 2 与直接用 seed+2 跑的结果一致，重跑结果相同；`tests/api/test_until.py` 2 passed）。
- [x] **H112｜CV `alphabeta`**（12-16：PLUMED ALPHABETA，s = Σ cᵢ(0.5 + 0.5 cos(φᵢ − refᵢ))，reference / coefficient 可以给一个值或每个二面角一个值；torch 对 numpy 4.3e-16，autograd 对有限差分 5.0e-10；与 `plumed driver` ALPHABETA 比，值差 9.6e-14、能量 7.7e-14、力 4.8e-13；CUDA + graphs 对 Reference 力 2.0e-13；ala2 上作 path B MetaD CV 在 Reference / CUDA 都跑通；`tests/torch_backend/test_alphabeta.py`、`tests/plumed_driver/test_alphabeta_plumed.py`）。
- [x] **H113｜MaxEnt 约束（sidecar 方法 `maxent`）**（12-16：PLUMED MAXENT，通过一个 `linear` 偏置作用，kappa = kT·conv(λ)，力与 PLUMED 的 kT·λ·s 相同，能量只差常数；λ 按 κ/(1+t/τ)·(s + err(λ) − at) 更新，支持 EQUAL / INEQUAL> / INEQUAL<、GAUSSIAN / LAPLACE 误差模型、TSTART–TEND 平均，并记录 work；按 PLUMED 的写法在第 0 步也更新；PLUMED 的 LAPLACE 截断实际从不生效（convert_lambda 收到的是 error_type），这里照原样；与 `plumed driver` 回放（新增 `maxent_replay`）比，5 种配置的 λ 和 work 逐位一致（PLUMED 打印的是 calculate() 里、本步更新之前的原始 λ，对比时错开一行）；runtime 端到端（谐振子、目标 0.1）：λ = −0.967（不动点 −1.60，学习率衰减，收敛慢），用本次运行的 samples.jsonl 离线重放得到完全相同的 λ，后半段 ⟨x⟩ = 0.114 ± 0.017；`tests/opes/test_maxent.py` 7 passed）。
- [x] **H114｜MetaD `tau`**（12-16：PLUMED METAD TAU，与 height 二选一，只用于 well-tempered：height = kT(γ−1)/τ·dt·PACE（γ=1 时为 kT/τ·dt·PACE），dt 取 config 的 run.timestep_ps，运算顺序与 PLUMED 相同；`metad_replay` 和 `metad_replay_multi` 遇到 tau 时写 TAU=；与 PLUMED 回放比（1D、2D，τ 15 ps、γ 8）：高度相对差 ≤ 5.9e-16，V(s_k) 差 ≤ 1.1e-12，均在 `test_metad_grid` 的舍入界内；同时给 height 和 tau、缺 biasfactor、缺 timestep 都会被拒绝；`tests/metad/test_metad_tau.py` 3 passed）。
- [x] **H115｜MetaD `dampfactor` + `calc_max_bias`**（12-16：PLUMED DAMPFACTOR，高度在 WT 衰减之后再乘 exp(−格点最大 V/(kT·damp))，可以不开 WT 单独用（这时 tau 换算为 kT·damp/τ·dt·PACE）；CALC_MAX_BIAS 在每次沉积后和重启时更新，写进 summary；height() 按 PLUMED getHeight 的顺序重写；与 PLUMED 回放比，WT+damp（1D）、只 damp（2D）、damp+tau（1D）三种配置：高度相对差 ≤ 6e-16，V 差 ≤ 8.7e-13，max bias 差 ≤ 3.6e-15，都在推导的界内（高度界按 tol_v/(kT(γ−1)) + tol_v/(kT·damp) + 4eps）；`test_metad_grid.py` 19 passed，`tau` / `calc_rct` 测试仍通过；`tests/metad/test_metad_damp.py` 3 passed）。
- [x] **H116｜MetaD `acceleration`**（12-16：PLUMED ACCELERATION，在线累计加速因子：每个样本（不只是沉积的样本，多 walker 时只算 walker 0）在本步 hill 之前取 V，累加 Δstep·exp(V/kT)，再除以 step，第一步只记起点；累计量存进 Sidecar state，可续跑；summary 里给出 "acc"；与 PLUMED 回放比：driver 里 getStride()=1，而 step 每帧增加 trajectory-stride，所以 PLUMED 的回放值等于逐步平均除以 stride，乘以 PACE 后与我们的结果相对差 ≤ 1.7e-15（界 6–8e-12）；中途存 state 再接着跑，结果与不中断完全相同；ala2 上 WT MetaD 同时开 calc_rct + calc_max_bias + dampfactor + acceleration，跑 300 步再续跑到 400 步，results log 的 summary 里 rct / max_bias / acc 都在，hills 数为 20；`tests/metad/test_metad_acceleration.py` 3 passed）。
- [x] **H117｜`cv.pairs.drmsd_reference`**（12-16：按 PLUMED DRMSD REFERENCE= LOWER_CUTOFF= UPPER_CUTOFF= TYPE=DRMSD / INTRA-DRMSD / INTER-DRMSD 的规则（colvar/DRMSD.cpp）从参考结构生成显式原子对的 drmsd CV：DRMSD 取全部 i<j，INTRA 只取块内，INTER 只取块间，保留 lower < d₀ < upper（严格不等，参考距离不取周期像）；与 `plumed driver` 对照（12 个原子、3 个以 TER 分隔的块）：三种类型的原子对数与直接计数一致（48 / 15 / 33）；PLUMED 的 shortcut 用 ostringstream（6 位有效数字）传参考距离，我们的 d₀ 同样取整后差 ≤ 5.1e-15，不取整时差 ≤ 1.1e-7，低于取整误差界 5e-7；`tests/plumed_driver/test_drmsd_reference_plumed.py` 3 passed）。
- [x] **H118｜PLUMED 输入前端扩展**（12-16：`spec.parse_plumed` 新增 PARABETARMSD、ALPHABETA（ATOMSn、REFERENCE / REFERENCEn、COEFFICIENTn）、DISTANCES GROUPA/GROUPB 带 MIN / ALT_MIN / MAX={BETA=}、RESTRAINT SLOPE（KAPPA 全为 0 时转成 linear，否则 harmonic 加 linear "<label>slope"）、METAD（HEIGHT/TAU、BIASFACTOR、TEMP、GRID_*、INTERVAL、CALC_RCT、RCT_USTRIDE、DAMPFACTOR、CALC_MAX_BIAS、ACCELERATION，FILE 忽略，自动加 sidecar metad）；原测试里把“RESTRAINT 同时带 KAPPA 和 SLOPE”当作不支持来断言，这一条改为正向测试；新的写法逐项与显式 config 相等，畸形输入带行号报错；PLUMED 输入（TORSION + RESTRAINT SLOPE + METAD）解析后在 ala2 上用 Job 跑 200 步，沉积 10 个 hill，summary 里有 rct / acc；`tests/spec/test_plumed_parser.py` 58 passed，`tests/api/test_plumed_input_run.py`）。
- [x] **H119｜PLUMED 输入前端再扩展**（12-16：COORDINATION（只接受 SWITCH={RATIONAL R_0 NN MM=2NN, D_0=0}；R_0= 关键字形式在 PLUMED 里会自动加 D_MAX，D_MAX 本身也拒绝；只给 GROUPA 时取组内原子对，PAIR 转成 contacts）、GYRATION 的其它 TYPE（转成 gyration_shape）、DIPOLE（norm，或 COMPONENTS 拆成 x/y/z）、PUCKERING（按分量拆成多个 CV，用 <label>.<分量> 引用）、DIHCOR、RMSD REFERENCE=<pdb>（转成 rmsd，带 reference_pdb，原子取 PDB 的 serial）；切分时花括号里的空格保留（PLUMED 写法）；原测试里断言 `GYRATION TYPE=TRACE` 不支持的那一条改成 TYPE=SPHERE（TRACE 现在支持）；逐项与显式 config 相等，畸形输入带行号报错；`tests/spec/test_plumed_parser.py` 68 passed）。
- [x] **H120｜PLUMED 输入前端：OPES_METAD**（12-16：ARG、SIGMA（只接受数值，ADAPTIVE 按用户决定 P1 拒绝）、BARRIER、PACE、TEMP、BIASFACTOR（含 inf）、EPSILON、KERNEL_CUTOFF、COMPRESSION_THRESHOLD、SIGMA_MIN、FIXED_SIGMA、NO_ZED、RECURSIVE_MERGE_OFF、CALC_WORK、EXTRA_BIAS=<label>.bias（映射成偏置名）；FILE / STATE_* / FMT 忽略；GRID_MIN / GRID_MAX / GRID_BIN 必须写在同一行（这是我们表格的参数，不是 PLUMED 关键字）；自动加 sidecar opes；每个输入只能有一个 METAD 或 OPES_METAD；逐项与显式 config 相等；ala2 上解析后的 OPES 输入（带 EXTRA_BIAS 和 CALC_WORK）跑 200 步，沉积 10 次，results log 里有 work；`tests/spec/test_plumed_parser.py` + `tests/api/test_plumed_input_run.py` 71 passed）。
- [x] **H121｜PLUMED → YAML 命令行**（12-16：`python -m om_sampling.spec.plumed PLUMED.dat [--base base.yaml] [--out config.yaml]`，把解析出的 cvs / biases / sidecar 方法和 base 里的 system / run / 其它块合并（base 的 sidecar 其它键保留，method 必须一致；base 不能自带 cvs / biases），写出可直接运行的 YAML；测试：合并结果读回后与预期一致，base 带 cvs 时报错；`tests/spec/test_plumed_parser.py -k cli`）。
- [x] **H122｜config → PLUMED 导出 `diagnostics.to_plumed`**（12-16：只调用 system 的 loader（不需要 run 块，不跑模拟）解析 CV，CV 和静态偏置用 `plumed_input` 翻译，metad 转成 METAD（HEIGHT/TAU、BIASFACTOR、TEMP、GRID_*、INTERVAL、CALC_RCT、DAMPFACTOR、CALC_MAX_BIAS、ACCELERATION），opes_metad 转成 OPES_METAD（我们的格点在 PLUMED 里没有对应，不写出），PRINT 里加上偏置值，参考文件写在输出旁边；其它表格类偏置会被拒绝；测试（ala2：torsion、distance、harmonic、upper wall，加 metad 或 opes）：导出后用 `parse_plumed` 读回，与原 config 的 cvs / biases 完全相同；`plumed driver` 读一帧时接受导出文件并正常打印；`tests/plumed_driver/test_to_plumed.py` 2 passed）。
- [x] **H123｜七种新 CV 与 PLUMED 对照 + 导出**（12-16：`plumed_input` 新增 dihcor（DIHCOR）、puckering（PUCKERING 各分量，周期分量用 PERIODIC=-pi,pi）、gyration_shape（GYRATION TYPE=，gyration_k 写成 PLUMED 代码实际认的 RGYR_k）、displacement（DISTANCE COMPONENTS）、axis_projection（PROJECTION_ON_AXIS）、vector_angle、cell（VOLUME / CELL）；三斜盒子里 4 帧、约 30 个 CV 与 `plumed driver` 的最大差 1.1e-12，谐振约束的能量 9.8e-14、力 2.3e-13；**发现并修正一处文档错误**：PLUMED 4 原子 ANGLE ATOMS=a,b,c,d 的两个向量是 a−b 和 d−c（Angle.cpp），等于 π 减去我们 vector_angle 的值；vector_angle 的定义（b−a 与 d−c 的夹角）没有改，spec 说明已改正，导出时写成 ATOMS=b,a,c,d，解析器把 4 原子 ANGLE 映射成 vector_angle(b,a,c,d)，解析器也接受 RGYR_k；`tests/plumed_driver/test_new_kinds_plumed.py`，`tests/spec/test_plumed_parser.py` 72 passed）。
- [x] **H124｜电荷类 / 接触类 CV 与 PLUMED 对照**（12-16：`plumed_input` 新增 dhenergy（DHENERGY GROUPA [GROUPB] I TEMP EPSILON）、dipole（DIPOLE GROUP，分量用 COMPONENTS）、contactmap_dist（CONTACTMAP … CMDIST）、bridge（BRIDGE SWITCHA / SWITCHB）、point_distance（FIXEDATOM + DISTANCE [COMPONENTS]）；`run_driver` 新增 charges 参数，通过 masses.mc 把电荷传给 PLUMED；12 个原子、4 帧：值的最大差 1.2e-13，谐振约束的能量 3.8e-14、力 1.9e-13；**又发现并修正一处文档错误**：PLUMED CMDIST 算的是 Σ(w·(s−ref))²（ContactMap.cpp），我们 contactmap_dist 是 Σw(s−ref)²，两者只在 w ∈ {0,1} 时相同；我们的定义不改，spec 说明已改正，导出时写 WEIGHT=√w，负权重拒绝导出；`tests/plumed_driver/test_charge_contact_kinds_plumed.py`）。
- [x] **H125｜native_q 与 PLUMED 对照 + 导出**（12-16：native_q 写成 PLUMED CONTACTMAP SUM，每对 SWITCH={Q R_0=0.01 BETA LAMBDA REF=r0}（Q 型开关函数 1/(1+exp(β(r−λ·REF)))，R_0 在 Q 里不起作用但 PLUMED 要求给出），WEIGHT=1/N；加进 `test_charge_contact_kinds_plumed.py`，与 PLUMED 的差 ≤ 1.7e-14，能量 / 力的界同 H124）。
- [x] **H126｜PLUMED 前端读回导出格式 + 标量 kind 往返**（12-16：`parse_plumed` 新增 DHENERGY、BRIDGE（SWITCH 或 SWITCHA/SWITCHB，RATIONAL MM=2NN）、CONTACTMAP（CMDIST+RATIONAL 转成 contactmap_dist，w = WEIGHT²；SUM+RATIONAL 转成 contacts；SUM+Q 且 WEIGHT=1/N 转成 native_q；支持全局 SWITCH=）、DISTANCE COMPONENTS、PROJECTION_ON_AXIS、VOLUME、CELL；min_distance 导出改为直接以 CV 名作 DISTANCES 标签、在 ARG 里引用 <label>.min（不再经过 CUSTOM），解析器把该分量映射回 CV；ala2 上 13 个标量 CV（dhenergy 一组 / 两组、bridge、contactmap_dist、contacts、native_q、alphabeta、min_distance、dihcor、vector_angle、gyration_2、dipole、volume）加 harmonic 和 metad：导出后读回，与原 config 相同（contactmap_dist 的权重经过 √ 再平方，差 ≤ 4 eps），PLUMED driver 接受导出文件（需要传 masses.mc）；原测试里断言 `DISTANCE … COMPONENTS` 不支持的那一条改成 SCALED_COMPONENTS；`test_to_plumed.py` 3、`test_plumed_parser.py`、`test_min_distance_plumed.py` 共 76 passed）。
- [x] **H127｜恒速拉伸 `runtime.smd`**（12-16：`smd: {bias, at_to, at_from, steps, replicas, seed_stride}`，给 harmonic 偏置生成 0→N 步的 update_schedule（该偏置原本不能带 schedule），副本 k 用 seed + k·stride 跑在 OUTDIR/rep<k>，走正常续跑路径，最后用 `analysis.smd_work` 汇总写出 smd.json；反向协议（Crooks / BAR）需要在 at_to 处平衡过的起点，所以单独配一个 smd config 再用 `smd_work --reverse`；谐振势里拖阱（κ 500，0→0.3 nm，4000 步，8 个副本）：Jarzynski ΔF = 1.745 ± 0.281，精确值 1.667，⟨W⟩ = 1.865 ≥ ΔF，判据与 `test_smd_work` 相同；副本 3 与 seed+3 的普通 Job 逐行一致；重跑结果相同；`tests/api/test_smd_runtime.py`）。
- [x] **H128｜`runtime.smd` 反向协议 + BAR**（12-16：`reverse: true, equil_steps: E`：每个反向副本先在进程内把偏置固定在 at_to 平衡 E 步（Langevin 参数与 run 相同，加 path A 偏置），末帧坐标存进 rev<k>/equil.npy，重跑时直接复用；然后从这组坐标出发把 at_to 拉回 at_from（seed + 1000 + k·stride），再用 `smd_work` 的 Crooks / BAR 合并正反向末态功；拖阱算例（平衡 2000 步 = 40 个弛豫时间）：BAR ΔF = 1.604 ± 0.183，精确值 1.667，⟨W_R⟩ = −1.342 ≥ −ΔF；`tests/api/test_smd_runtime.py` 2 passed）。
- [x] **H129｜PLUMED 前端 / 导出：OPES_METAD_EXPLORE、PBMETAD**（12-16：解析 OPES_METAD_EXPLORE（必须带 FIXED_SIGMA，因为我们的 opes_explore 固定 sigma，PLUMED 不带它时会重标 sigma，是另一种算法；EXTRA_BIAS / CALC_WORK / EXCLUDED_REGION 拒绝；sidecar 用 opes_explore）和 PBMETAD（ARG、SIGMA、HEIGHT、PACE、TEMP、BIASFACTOR、GRID_*，FILE 忽略；sidecar 用 pbmetad）；`to_plumed` 导出这两种（PBMETAD 每个 CV 一个 HILLS 文件）；每个输入只允许一个表格类偏置；ala2 上导出→读回与原 config 相同，PLUMED driver 接受；`test_to_plumed.py` + `test_plumed_parser.py` 77 passed）。
- [x] **H130｜`to_plumed` 导出 ves、opes_expanded**（12-16：ves → BF_LEGENDRE / BF_FOURIER（+ TD_WELLTEMPERED）+ VES_LINEAR_EXPANSION + OPT_AVERAGED_SGD（COEFFS_FILE=coeffs.data）；opes_expanded → ECV_UMBRELLAS_LINE + OPES_EXPANDED（FILE=DELTAFS，表格网格同 OPES 一样丢掉）。行由 `plumed_driver._ves_lines` / `_opes_expanded_lines` 生成，ves_replay / opes_expanded_replay 也改用这两个函数，两边写出的行一致；辅助 action 标签 `<bias>_bf<k>` / `_td` / `_opt` / `_ecv`；ala2 上 PLUMED driver 接受导出文件；test_to_plumed + tests/ves + tests/opes_expanded 回放 18 passed）。
- [x] **H131｜PLUMED 前端读 VES / OPES_EXPANDED**（12-16：`parse_plumed` 新增 BF_LEGENDRE / BF_FOURIER、TD_WELLTEMPERED、VES_LINEAR_EXPANSION（必须由后面的 OPT_AVERAGED_SGD BIAS= 补全，STRIDE = pace，输出文件关键字忽略）→ ves；ECV_UMBRELLAS_LINE + OPES_EXPANDED ARG=<ecv>.*（GRID_* 同 OPES_METAD 写在行上）→ opes_expanded；其他基函数 / 目标分布 / 优化器 / ECV 按不支持拒绝；H130 导出读回与原 config 相同；test_plumed_parser + test_to_plumed 87 passed）。
- [x] **H132｜`custom` CV（PLUMED CUSTOM / MATHEVAL）**（12-16：参数 args / var（缺省 x、y、z、t，同 PLUMED）/ func；语法和函数照 Lepton（plumed-2.10.1 lepton/Parser.cpp、Operation.h：^ 右结合，常数 pi、e 等，step(x) = x ≥ 0，select、square、cube、recip、sec/csc/cot、atan2、min/max、erf/erfc 等；delta、floor、ceil、反双曲等不支持）；`spec/expression.py` 解析成后缀程序，`backends/torch/custom_cv.py` 在 TorchScript 里解释执行（程序是 int 列表，常数是 buffer，没有 host 同步），numpy 参考用 math 直接对语法树求值；和 model 一样是终端 CV（`TERMINAL_KINDS`）；test_custom_cv.py 13 个（torch vs numpy 2.2e-16，autograd vs FD 2e-10）；test_new_kinds_cuda 加 custom，CUDA Graphs 与 Reference 一致）。
- [x] **H133｜custom 与 PLUMED 对照 + 导出**（12-16：`plumed_input` 把 custom 写成 CUSTOM ARG VAR FUNC=<全括号 Lepton 式> PERIODIC=NO，排在 combine 之后；ala2 帧上 5 个表达式覆盖全部函数，TorchForce / numpy vs PLUMED 最大 2.2e-12（容差 1e4·eps·max|Q|），偏置能量 1.7e-10、力 4.3e-9（容差 1.7e-9 / 1.7e-8）；test_custom_plumed.py）。
- [x] **H134｜PLUMED 前端读 CUSTOM / MATHEVAL**（12-16：→ custom，PERIODIC 只接受 NO，FUNC={...} 也接受；to_plumed 导出读回（FUNC 改写成全括号式，语法树相同）；test_plumed_parser + test_to_plumed + trig / combine 对照 + test_cvset + spec 共 138 passed）。
- [x] **H135｜PLUMED 前端：BIASVALUE、输出行**（12-16：BIASVALUE ARG= → linear（kappa 1、at 0；PLUMED bias/BiasValue.cpp 里偏置 = 各参数之和）；PRINT / FLUSH / DUMPDERIVATIVES 不再报错：不带标签、ARG 必须是已声明的标签或 label.component，接受但不翻译（输出频率和文件由 run: 块管），`parse_plumed(text, ignored)` 列出这些行，命令行打到 stderr；test_plumed_parser 82 passed）。
- [x] **H136｜PLUMED 前端：MOLINFO 下的 @phi- / @psi-**（12-16：TORSION ATOMS=@phi-N / @psi-N（可带链字母 @phi-AN）→ torsion "phi:R" / "psi:R"，R = 残基 N 在 MOLINFO STRUCTURE pdb 里的 0 基序号（读 ATOM / HETATM 到第一个 ENDMDL；pdb 必须按拓扑顺序列出 System 的残基）；其他 @ 简写拒绝；ala2 上原子与 config 的 phi / psi 相同，PLUMED 用同一输入（自己查 MOLINFO）算出的扭角与我们差 5.1e-13（容差 1e4·eps·π）；test_molinfo_shortcuts_plumed.py）。

## 1120｜PTP1B 应用、复杂 CV 性能与下一代执行架构

记录日期：**2026-11-20**。来源：用户本日提供的 PTP1B / 复杂 CV / 平台扩展讨论。预算为提案；已有代码缺口另见 [CODE_GAPS_2026-11-20](docs/archive/CODE_GAPS_2026-11-20.md)。是否算"完成"按各项完成标准由用户定。

### 目标与论文主线

**用 PTP1B 作为候选真实体系，检验复杂、可组合的结构描述符在消费级 GPU 上持续运行的成本，以及有限 GPU 预算下获得构象热力学结果的可行性。**

软件论文重点：CV 复杂度增长时，Spilopelia 的吞吐量、共享计算收益和完整作业成本。分子应用重点：WPD / PDFG / α7 / 水与远端接触网络能否改善状态识别和采样。应用机制需要独立证据；高维描述符的执行效率和自由能估计的统计效率分别验收。PTP1B 先作为候选挑战，不替换已进入稿件的 SERT 证据，不把全部长期扩展变成当前稿件前置条件。

### 已有底座与待建设能力（1120 核对）

| 能力 | 当前依据 | 对本清单的意义 |
|---|---|---|
| `CVSpec` 的原子选择、参数、单位、PBC 约定 | `src/om_sampling/spec/cv.py`、`docs/physics_contract.md` | 新组合图沿用现有物理语义 |
| TorchForce / MOLINK 两条力路径与共同 Sidecar | `src/om_sampling/runtime/api.py`、`runtime/molink_force.py` | 复用物理执行与自适应更新分离的架构 |
| PBMetaD、OPES_METAD_EXPLORE、VES、OPES_EXPANDED 第一版及两后端接入 | `docs/archive/method_roadmap.md` | 长解析采样 V4、广泛组合覆盖仍待补 |
| pair / RMSD / PATHMSD / hydration / Steinhardt / group / COMBINE | `docs/STATUS.md`；原生模块 `ost_geom_bias`（现为 0.8.22） | 先用现有能力建立 CV 梯度与性能基线 |
| 通用 CVGraph 编译 | 1120-06 第一版已实现 | S3 等后续 → ROADMAP_v2 v2.0 D |
| 多自适应 bias 与多 walker | `sidecar/methods/composite.py`、`sidecar/multi.py` | `composite` 可同时跑 1–4 个 metad / opes_metad 分量（含多 walker，见 1120-08）；其余组合仍拒绝 |
| Atlas 的 194 个候选与 12 类 GPU 原语 | [GPU CV Atlas](spilopelia_GPU_CV_Atlas_2026-11-10.md) | 长期能力地图 |

### 优先级与依赖

| 顺序 | 待办 | 为什么先做 | 下一阶段入口 |
|---|---|---|---|
| P0：应用与基线 | 1120-01～05 | 先确定科学目标及现有后端成本，得到真实瓶颈 | 可复现输入、基准协议、预算与继续/停止条件 |
| P1：底层升级 | 1120-06～08 | 支撑复杂描述符组合，减少重复计算和重复接线 | 最小图编译闭环及其真实收益 |
| P2：复杂原语 | 1120-09～13 | 以应用需要选择首个消费者 | 每条路线独立设计、对拍、真实 runner 验收 |
| P3：执行优化 | 1120-14 | 由 profiling 判断 launch 是否值得继续优化 | 独立正确性、提交/恢复和端到端成本证据 |
| 收口 | 1120-15 | 每阶段形成可复核结果 | 软件性能结论与分子科学结论分别写清 |

### P0｜PTP1B 与复杂 CV 基线

- [ ] **1120-01｜核验 PTP1B 参考研究，冻结可比较的目标。**

  **进度（11-23）：** 论文正文已核对，SI 未读（`docs/archive/design_ptp1b_cv.md`）。

  **为什么：** 用户提供的 JCIM 2023 研究 *A Conserved Local Structural Motif Controls the Kinetics of PTP1B Catalysis* 提供了慢构象转变和隐藏自由度的候选案例。累计轨迹长度、计算吞吐与构象平衡需要分别定义。

  **怎么做：** 查原文、SI、数据和方法，记录 DOI、定位页/图/表、体系构建、温度、力场、质子化及两态划分；确认 PDFG motif 的具体二面角与 D181–C215 距离的原子定义，区分距离投影和完整构象状态。下表保留用户提供的线索，**本次未独立核验论文数值**。

  | 待核验线索 | 后续核验问题 |
  |---|---|
  | Anton 2，普通 MD 累计 2.6 ms | 轨迹组成、各起点与条件；累计时间口径 |
  | Closed → Open 4 次；Open → Closed 0 次 | 对应哪组轨迹、状态与事件定义 |
  | Accelerated Weighted Ensemble（AWE）；walker 单轮 100.8 ps | 轮次、总采样、权重与速率估计方法 |
  | ΔG(Closed → Open) = −2.6 ± 0.1 kcal/mol | 来源、符号、两态积分范围、误差定义与系统条件 |
  | NMR 推导约 −2.1 kcal/mol | 实验条件、模型假设及其与模拟状态划分的关系 |
  | 尚未找到可比 ns/day / wall-clock | 继续核对 SI；缺失时标记未报告，不推算 Anton 吞吐 |

  **完成标准：** 一份带原始来源定位的参考记录，明确哪些值可作定量目标、哪些仅作背景；统一采用 `ΔG = G_open − G_closed = −kBT ln(P_open/P_closed)`。体系或条件不一致时，写明差异和比较范围。文献的 ±0.1 kcal/mol 不自动成为本项目的验收容差。

- [ ] **1120-02｜建立完整、可复现的 PTP1B 体系和初始构象集合。**

  **进度（11-23）：** 1SUG / 2CM2 体系（2–284，48.6k 原子）与 1 ns 平衡完成；缺 α7（用户可用 MODELLER 补）（`experiments/2026-11-22_ptp1b_system/`）。

  **为什么：** 需要从 closed / open 两端检验初态依赖，并确保 α7 等所需结构在所选构建中实际存在。

  **怎么做：** 固定结构来源、构建边界、缺失残基处理、配体/底物条件、力场、水模型、离子、质子化、温压和积分参数；保存原子/残基编号映射及参考结构。检查 WPD、PDFG、α3/α6/α7 与水区域选择，先完成局部几何、PBC、能量/力和短程稳定性验证。各后端使用相同体系与可比运行设置。

  **完成标准：** 可复用的输入、构建记录、closed/open 起点、原子映射与冒烟结果；体系条件与 1120-01 的比较边界明确。输出按项目惯例放 `experiments/<实际日期>_ptp1b_<主题>/`。

- [ ] **1120-03｜冻结 CV 复杂度阶梯和 PTP1B 状态判据。**

  **进度（11-23）：** CV 阶梯 C1–C5 与两态盒子完成，晶体上复现论文（`experiments/2026-11-22_ptp1b_cv/`）。

  **为什么：** WPD 开合距离是候选低维观测；PDFG、远端接触与水可能提供额外慢自由度。性能试验也需要可量化的复杂度轴。

  **怎么做：** 先离线检查已有参考构象和短轨迹，再逐层增加描述符。每层记录原子数、唯一 pair 数、重复 pair 比例、二面角数、参考帧数、输出维数、邻域规模与临时内存。先保留高维诊断读数，再选择少量用于偏置的坐标。

  | 层级 | 候选内容 | 用途与依赖 |
  |---|---|---|
  | C0 | 无 CV / 无偏 OpenMM | 同体系 MD 底价 |
  | C1 | WPD loop 距离、少量接触/局部二面角 | 现有能力，简单 CV 基线 |
  | C2 | WPD + PDFG 多二面角及周期嵌入 | 检查局部耦合和距离投影中的混态 |
  | C3 | 加入 α3–α6–α7 的数百个平滑接触 | pair 复用与远端网络成本 |
  | C4 | PATHMSD / CV-space path，多参考构象 | 帧数、对齐和路径梯度成本；具体 path 形式按已有支持选择 |
  | C5 | 水/图/谱/冻结 ML 描述符 | 长期扩展后加入；逐项标记实现和后端可比范围 |

  **完成标准：** 一份带数学定义、参数、单位、PBC、周期处理和参考结构的 CV manifest；状态判据能区分待比较的构象。各层组合是实验提案，现有配置的嵌套 COMBINE 限制需明确；复杂组合由 1120-06 承接。性能测试中的输出维数与自适应偏置维数分别记录。

- [ ] **1120-04｜完成同一 PTP1B / 同一 GPU 上的复杂度性能基准。**

  **进度（11-23）：** 0.8.15 下 C1–C5 单步计时（含 PLUMED、TorchForce）与完整自适应作业完成；完成标准里的 profile 细项（VJP、launch 数、峰值内存等）齐不齐没核对（`experiments/2026-11-22_bench_ptp1b_v2/`）。

  **为什么：** 核心问题是复杂 CV 增长时，GPU 执行与共享计算能保留多少模拟吞吐。需同时测量单步增量和完整作业成本。

  **怎么做：** 对 C0～已实现最高层，比较无偏 OpenMM、openmm-plumed、Spilopelia TorchForce、Spilopelia MOLINK CUDA。先在相同构型、冻结 bias 上对拍 CV 值、bias 能量和原子力，再测固定工作量；随后测实际自适应作业。固定体系、卡、精度、步长、约束、PME、报告/检查点频率、偏置参数与更新时序；PLUMED CPU 线程数做有界扫描并报告最佳实测配置。采用预热和轮换顺序的重复计时，记录 GPU 争用与 CPU 配置。

  记录循环 ns/day、完整 `Job.run()` ns/day、启动/编译/收尾、换表/Sidecar/checkpoint 成本；profile 前向 CV、VJP、bias、力归约、传输/同步、launch 数和峰值内存。异步重叠存在时分别报告事件时间与关键路径，不把各项机械相加。无独立可测阶段时报告合并阶段和归因限制。未开 profiler 的运行用于最终吞吐数字。

  定义 `ΔT_backend(C) = T_backend(C) − T_OpenMM`，以及同口径 `S(C) = T_openmm-plumed(C) / T_Spilopelia(C)`；`C` 用上述规模参数描述。共享计算前/后的配对测量由 1120-07 承接。现有 PLUMED 构建若缺某 action，记录覆盖缺口；不重编 PLUMED，不改变生产环境。语义不匹配的组合单独列出。

  **完成标准：** 原始计时、版本/构建、配置、线程数、重复轮次和误差范围可追溯；形成复杂度—开销/吞吐/内存曲线。结论以测得的增长趋势为准；Anton 2 暂无同条件吞吐，性能结论限定于本次对照后端。

- **1120-05｜有限 GPU-hours 的 OPES 构象热力学挑战** → ROADMAP_v2 v3.0（独立分子应用、固定预算重复实验）。已做：两轮试点 + 三组 CV 18 × 50 ns 零 NaN（`experiments/2026-11-26_ptp1b_cv_arms/analysis/RESULTS.md`）；ΔG 未报（缺两端重复往返和一致的重加权）。

### P1｜组合与共享能力

- **1120-06｜CVGraph Compiler 最小组合图编译闭环** ✅ 2026-11-20/23（第一版：计划报告、S1、S2、S4-lite、S6）`experiments/2026-11-20_cvgraph/RESULTS.md`、设计稿 `docs/archive/design_cvgraph.md`；S3 → ROADMAP_v2 v2.0 D。CG1–CG5 用户 11-20 "可以"，S2 / S4-lite 用户 11-23 "可以做"；用户 2026-11-20 "你把他的分工全部丢过去"（通用 CSE / 多模块一个 Force / 跨 Force 邻居表归 molink）。

- [ ] **1120-07｜用消融量化共享描述符的收益。**

  **进度（11-23）：** 消融完成：只有高重复（63%）的 W-share 有收益（−11%），PTP1B 层无收益（`experiments/2026-11-22_ablation/`）。

  **为什么：** 多 CV 同时存在时，复用收益需要直接证据，不能仅由 GPU 驻留或编译图的存在推断。

  **怎么做：** 固定 CV 数学定义、输出和 bias，对比现有执行、图执行但关闭共享优化、图执行并启用共享优化。选择共享 pair / group / path / 邻域的工作负载，也保留少共享的控制组；统计实际几何评估次数、邻域构建次数、launch、临时存储、VJP 与归约时间，复用 1120-04 的计时协议。

  **完成标准：** 原子力与 bias 能量一致，展示哪些规模下共享减少开销、哪些规模下调度和内存成本抵消收益；给出完整 Job 成本，明确收益来自哪项优化。

- **1120-08｜多 bias 组合与方法相关多 walker 的状态合同** ✅ 2026-11-25 `experiments/2026-11-25_composite_mw_accept/`、`experiments/2026-11-23_opes_multiwalker/RESULTS.md`（composite 两条腿、多 walker OPES / composite、分量冻结；合同 contract §5.1f / §6，各方法 walker 限制在 contract Limits，无单独支持矩阵文件）。用户 11-23 "你负责 继续干"；多 walker composite（设计稿 §3a）用户"可以"。

### P2｜复杂 CV 的后续能力路线

共同要求：前向与 VJP 可验证、GPU 常驻路径可追踪、PBC/邻域/单位明确，并用实际 MD runner 测成本。按应用需要选择首项，不一次性铺开全部候选。

- **1120-09｜Spatial / Water Graph（水桥、孔道占据、动态氢键网络）** → ROADMAP_v2 v2.0 B。

- [ ] **1120-10｜Spectral CV：SPRINT、图拉普拉斯谱与软连通性。**

  **为什么：** 用高计算量的全局图描述检验 GPU 后端，也提供接触网络的候选低维读数。

  **怎么做：** 定义平滑加权图、谱量和归一化；复用稀疏图/SpMV，选定需要的谱分量；明确求解残差、特征值交叉/简并处理和特征向量符号约定。先从小图独立稠密参考和有限差分做起，再测试蛋白局部网络。

  **完成标准：** 在声明的谱间隙/数值范围内值与 VJP 通过参考，简并情形有明确行为；真实 runner 中成本、内存与数值稳定性可接受后才开放偏置用途。

- [ ] **1120-11｜Permutation CV：PIV、稳定排序与软匹配。**

  **为什么：** 水/离子等可交换粒子的描述需要置换不变性，并明确排序变化对力的影响。

  **怎么做：** 定义距离向量、稳定 tie 规则或 soft assignment / Sinkhorn；先区分硬排序的分段梯度和软匹配实际改变的 CV。复用 sort/select、平滑归约和邻域；对软匹配记录正则参数、迭代残差及截断算法的梯度定义。

  **完成标准：** 重标号后的值和相应力映射一致，交叉/tie/重合测试可复核；近切换处符合所定义的偏置语义。首个实际粒子数规模的 runner 与性能记录完成。

- **1120-12｜Field CV（可微空腔体积、密度场与孔道）** → ROADMAP_v2 v2.0 B（Field/Cavity 列为下一候选）。

- **1120-13｜Neural CV Runtime（冻结模型前向与原子力 VJP）** → ROADMAP_v2 v2.0 C。

### P3｜执行优化与结果收口

- **1120-14｜按 profiling 证据评估原生 CUDA Graph replay** → ROADMAP_v2 v2.0 D。用户 2026-11-20 "你把他的分工全部丢过去"：归 molink（需求见 `docs/archive/design_cvgraph.md` §0.3 M-A）；molink 第 0 步估计只做 MOLINK 层 graph 每步最多省 ~1.4%（molink `experiments/2026-11-20_ma_launch_share/RESULTS.md`，本窗口未核实）。

- **1122-01｜不同 CV 用不同频率算力（多时间步长 MTS）** → ROADMAP_v2 v2.0 A。用户 2026-11-22："问题是 有的 cv 频率 可以不一样是吧。。。"；随后"总之 可以 来（慢慢来。。同意吧 todo 里挂着"。

- [ ] **1123-01｜PTP1B 试点 B 组（cvpath s_PDFG）NaN。** 【2026-11-23 挂起。用户先是"我们接下来 不是 死磕这个玩意儿 。。。 我们接下来是 死磕加速 和方法 （ 别搞错方向了喂"，随后"你可以先给他挂起来"】

  **现状：** B 组 6 条都在 2–12 ns 内报 `Particle coordinate is NaN` 退出。逐步重放不能逐位复现原轨迹，6 条重放里也没出 NaN。离路径远（z 大）、s 在两端之间跳的时候，有力尖峰，最高 7.3 万 kJ/mol/nm，落在 Phe182 N 上。有限差分：离路径近时和解析力一致到 1e-3；离路径远时要把步长缩到 1e-5 nm 才开始收敛，"力算错了"（H2）没排除。证据 `experiments/2026-11-23_ptp1b_nan/RESULTS.md`。

  **重开时：** 先用 double 精度的 CPU 参考实现，在力尖峰的构型上核对 cvpath 的力（排除 H2）；再从方法上考虑给 z 加墙、减小 λ、或把 s 的 σ 调大。

- **1120-15｜软件证据与分子科学证据分别收口到稿件** ✅ 2026-11-29 预印本 v1 `paper/PREPRINT_CLOSEOUT_2026-11-29.md`；后续 → ROADMAP_v2 §1。

## 1126｜段边界性能压缩（用户 2026-11-26："我们这边 主要压缩性能 你给写一个todo 和state"）

来由：三组 CV 在 5090 上 G0 / G1 / G2 = 251 / 291 / 311 µs/步（纯 OpenMM 209），多出部分随 OPES 表格变大而变大（`experiments/2026-11-26_ptp1b_cv_arms/PLAN.md` §9）。完成标准：G2 ≤ 240 µs/步、不再"表格越大越慢"、每刀逐位不变并同卡实测——已达成（G2 从头跑 225 µs/步）。

- **1126-00｜边界拆账（只读诊断）** ✅ 2026-11-27 `experiments/2026-11-27_boundary_perf/RESULTS.md`
- **1126-01｜表值走二进制、不经 Python list** ✅ 2026-11-27 合入线上 `experiments/2026-11-27_boundary_perf/RESULTS.md`
- **1126-02｜样条系数搬上 GPU（0.8.21）** ✅ 2026-11-27 合入线上 `experiments/2026-11-27_gpu_spline/RESULTS.md`
- **1126-03｜Sidecar 表尾（支撑盒 + OPES 循环改 C++）** ✅ 2026-11-27 合入线上 `experiments/2026-11-27_boundary_perf/RESULTS.md`
- **1126-04｜边界读数减负（float64 合同不变）** → ROADMAP_v2 v1.1（V1.1-4）
- **1126-05｜f 的 sigma 与三组 900 ns 正式运行** ✅ 2026-11-29 `experiments/2026-11-26_ptp1b_cv_arms/analysis/RESULTS.md`（18 条跑满 50 ns、零 NaN；预印本 §3.7、SI §S9.10）
- **1126-06｜checkpoint JSON 二进制化（C2/C3）** ✅ 2026-11-27 合入线上 `experiments/2026-11-27_boundary_perf/RESULTS.md`（G2 50 ns checkpoint 238 → 4.7 ms）
- **1126-07｜OPES 表在 GPU 上由 kernel 算（0.8.22）** ✅ 2026-11-27 合入线上 `experiments/2026-11-29_g2_plumed_speed/RESULTS.md`（G2 225 µs/步，对 openmm-plumed 1 线程 2.11×）；1D/3D、周期边界与 `OPES_EXPLORE` 泛化 → ROADMAP_v2 v1.1
- **1126-全栈合入** ✅ 2026-11-27 21:17 `.commit_drafts/2026-11-28_1250_boundary_perf_merge.md`

仍有效的约定：
- `run.mode: async` 不用于三组对照（会改变偏置生效时机，轨迹和 strict 不同）。
- 论文主图 2（横轴 GPU 小时）：正式作业跑的是 0.8.20；最后用优化后代码在同一张卡上按每组实测 µs/步换算，正文写明。

---

本日归档的方向（2026-11-20）：**保留 PTP1B；用复杂 CV 的可持续执行和有限预算热力学作为两条证据线；优先建设组合图与共享计算能力，再按需求扩展复杂原语。** 下一阶段统一按 ROADMAP_v2 推进（2026-11-29 收口）。
