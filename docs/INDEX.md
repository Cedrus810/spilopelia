# openmm-ES 文档索引（2026-11-23 从 CLAUDE.md 移出，内容未改）

CLAUDE.md 只留规则和入口；版本表、专题设计稿、PLUMED 构建细节、测试耗时、体系放在这里。现状以 `docs/STATUS.md` 开头为准。

**归档（2026-11-23，用户"A+B+C 全做"）**：11-20 及更早的 16 份交接移到 `docs/archive/handover/`；作废 / 已结束的提案（v0.2 设计稿 `OpenMM_ES_Plan.md`、v0.2→v0.3 审阅、string 收尾提案、11-01 性能修复提案、hydration 邻居筛选提案、V1 交付报告）移到 `docs/archive/`。其他文档正文里还写着旧路径的，按文件名去这两个目录找。

## 原生模块版本（`ost_geom_bias`）

源码 = **`build/molink/` = 0.8.22**（2026-11-27 21:17 换入，用户"a. 现在就把加速补丁（0.8.22 和两边的改动）合进线上 √"；0.8.20 备份 `experiments/2026-11-27_gpu_spline/live_before_merge/build_molink_0.8.20_backup/`；0.8.20 当初是 2026-11-26 换入、用户"可以"；0.8.19 备份 `experiments/2026-11-26_drmsd/build_molink_0.8.19_backup/`；0.8.18 / 0.8.17 / 0.8.16 备份 `experiments/2026-11-24_layer_streams/build_molink_0.8.1{8,7,6}_backup/`）。版本号升小数点后第二位（`docs/design_molink_leg.md`）。

| 版本 | 改了什么 | 构建 / 证据 |
|---|---|---|
| 0.8.22（2026-11-27 换入） | 0.8.21：二维非周期表的样条在 GPU 上拟合（`docs/design_gpu_spline.md`）；0.8.22：OPES 表在 GPU 上由 kernel 算（`docs/design_opes_gpu_table.md`），加 `libost_opes_host.so`（OPES 循环改 C++）。逐位验收见 `experiments/2026-11-27_gpu_spline/RESULTS.md` | `experiments/2026-11-27_gpu_spline/build_v3` |
| 0.8.20（2026-11-26 换入，用户"可以"） | pair 求和加 `pcv_fn` / `pcv_sqrt`：新 CV `drmsd`（`docs/design_drmsd.md`）。不含 drmsd 的配置输入逐字节不变，10 个 PTP1B 变体和 0.8.16 逐位相同（181）；tests/molink 231 passed（181） | `experiments/2026-11-26_drmsd/build_v1` |
| 0.8.19 | geomBiasKernel：cvpath 的折返差只算一次；dE/ds、combine 的正向求和和反向链式法则都改成按接收的 CV 分线程（各自按原顺序累加）。与 0.8.16 逐位相同（10 个 PTP1B 变体，181），tests/molink 209 passed / 2 skipped（fulda）；5090 C5 开异步 201.8 → 198.5 µs/步 | `experiments/2026-11-24_layer_streams/build_v9` |
| 0.8.18 | 分支流用设备最高优先级建；力缓冲的清零从 fork 之前挪到 fork 之后（分支不用再等它）。与 0.8.16 逐位相同（10 个 PTP1B 变体，181），tests/molink 208 passed（fulda）；配 molink 异步执行（构建 async-20261124T204854），5090 PTP1B C5 每步 201.7 µs、C3 188.6 µs | `experiments/2026-11-24_layer_streams/build_v8` |
| 0.8.17 | 模块内分流（msd / 水合 / Steinhardt 各一条流，事件分叉、汇合）；hydKernel 加 float 预筛并跳过 tile；pairForce 把单条目的行改成一个线程一行；msdKernel 归约 / 扫描跳过只加 +0 的层，值个数改成编译期常量。与 0.8.16 逐位相同（10 个 PTP1B 变体，181 和 5090），tests/molink 208 passed（fulda）；5090 PTP1B C5 每步 270.0 → 223.0 µs，C3 214.7 → 206.7 | `experiments/2026-11-24_layer_streams/build_v5` |
| 0.8.16 | geomBiasKernel：能量项 / 链式行的算术并行、线程 0 只累加；每点 (CV, 槽位) 列表；torsion 角度与梯度分两个 warp；trig 行 sincos。与 0.8.15 逐位相同（10 个 PTP1B 变体），tests/molink 208 passed（181）；PTP1B C2 20 个 CV 每步附加 5090 +19.1 → +12.1 µs（molink 代测） | `experiments/2026-11-23_c2_torsion_perf/build_v4` |
| 0.8.15 | geomBiasKernel 一个 block 64 线程，与 0.8.14 逐位相同；PTP1B C5 每步 386 → 282 µs（5090） | `experiments/2026-11-22_geombias_split/build_v3` |
| 0.8.14 | COMBINE 行加 `comb_func`（`trig` 的 cos / sin、`cvpath` 的 CVPATH 行）；不含新行的配置与 0.8.13 逐位相同 | `experiments/2026-11-22_ptp1b_base/build_v2` |
| 0.8.13 | geomBias pow 快速路径 + CSR 暂存，与 0.8.12 逐位相同（11-22 09:45 换入，用户"可以 换"） | `experiments/2026-11-22_geombias/build_v2` |
| 0.8.11–0.8.12 | pathKernel 整 warp；RMSD 最优旋转改 QCP（Jacobi 回退），与 0.8.10 差舍入级 | `experiments/2026-11-22_hyd_path/` |
| 0.8.9–0.8.10 | Steinhardt CSR、每 warp 2 中心，与 0.8.8 逐位相同 | `experiments/2026-11-22_q6_csr/build_v2`（0.8.9）、`build_v5`（0.8.10） |
| 0.8.8 | 嵌套 combine / pair 共享（CVGraph S6） | `experiments/2026-11-20_cvgraph/build_v11/` |
| 0.8.7 及更早 | 见 `docs/STATUS.md` "Snapshot history" | — |

`build/molink/` 的备份：0.8.15 → `experiments/2026-11-23_c2_torsion_perf/build_molink_0.8.15_backup/`；0.8.13 → `experiments/2026-11-22_geombias_split/build_molink_0.8.13_backup/`；0.8.7 → `experiments/2026-11-22_q6_csr/build_molink_0.8.7_backup/`；0.8.6 → `experiments/2026-11-18_pbmetad_molink/build_molink_0.8.6_backup/`。

## 专题设计稿（动到对应部分之前读）

| 文件 | 何时读 | 状态 |
|---|---|---|
| `docs/ROADMAP_v2_2026-11-29.md` | 核对预印本提交材料、v1.1 生产基线和 v2.0 开发顺序 | 2026-12-03 更新。MTS、SERT 水桥、冻结 Neural CV、同卡基准及 v3.0 方法验证 |
| `docs/design_ptp1b_cv.md` | 动 PTP1B 体系、CV 清单或两态定义 | 1120-01 论文核对（JCIM 2023 Yeh 等，DOI 10.1021/acs.jcim.3c00286，正文已读、SI 未读）+ 1120-03 CV 清单；P1–P6 用户"往下走就行了"= 按建议，P2 施工时按论文改为 loop 自身叠合 RMSD。体系 `experiments/2026-11-22_ptp1b_system/`、清单 `experiments/2026-11-22_ptp1b_cv/` |
| `docs/design_ptp1b_base.md` | 动 `trig`、`cvpath`、`om_sampling.bench`、`om_sampling.analysis.opes_dg` | B1–B5 用户"好了继续"= 按建议；B1–B4 已实现 |
| `docs/design_drmsd.md` | 动 pair 类 CV、加 `drmsd`（模块 0.8.20） | D1–D4 已定并合入 0.8.20；PTP1B 三组对照 G2 的偏置坐标 |
| `docs/design_gpu_spline.md` | 动 `PathBMolink` 换表、`ost_spline_host.cpp` 或模块的 table_* | TODOLIST 1126-02(b)；D1–D5 已定，0.8.21 经 0.8.22 于 2026-11-27 21:17 合入线上 |
| `docs/design_boundary_binary.md` | 动表 / checkpoint 在 Sidecar 和 MD 之间怎么传、OPES 的 C++ 循环 | C1–C3 接口约定；已与 molink `b6-20261127T102558` 及 OPES C++ 一同于 2026-11-27 21:17 合入线上 |
| `docs/design_opes_gpu_table.md` | 动 OPES 的表怎么算、模块的 `table_src` | 方案 B（D1–D6 已定）；模块 0.8.22 已于 2026-11-27 21:17 合入线上（5090 G2 50 ns 357 → 228 µs/步） |
| `docs/design_walker_systems.md` | 动 api 多 walker 的体系加载（`_load_system`、`system: walkers`） | W1–W3 已定并实现；完成 P1 双起点多 walker 验收 |
| `docs/design_composite_one_force.md` | 动 composite 在 MOLINK 腿上的建 Force（`molink_force.py` PathAMolink / PathBMolink、`api.py` composite 分支） | 草案，B1–B2 待定（归入 `docs/ROADMAP_v2_2026-11-29.md` v1.1）；M-B 多模块把 1 + K 个 MOLINKForce 合成 1 个 |
| `docs/design_multibias.md` | 动多 bias / 多 walker | 1120-08；多 walker OPES_METAD、composite、分量冻结与多 walker composite 均已实现并验收（`experiments/2026-11-25_composite_mw_accept/`） |
| `docs/design_cvgraph.md` | 动 CV 组装、`molink_force.py` 的 `_cv_entries` 一族或 combine | 1120-06；CG1–CG5 用户"可以"（含 CG3 续跑门）；第一版已实现（计划报告、S1 一个作业一个 MOLINKForce、S2 pair 跨 CV 去重、S4-lite、S6 嵌套 combine；§6），S3 与 eABF 合并留第二版；Graph replay、多模块一个 Force、跨 Force 邻居表、通用 CSE 编译器归 molink（用户 2026-11-20 "你把他的分工全部丢过去"，§0.2） |
| `docs/design_readout.md` | 动 `PathABias.evaluate_cvs`、`backends/torch/steinhardt.py` / `hydration.py` / pair 块 | RO1–RO3 用户"可以"；O1 已实现，只改了 Steinhardt（`experiments/2026-11-22_readout/`） |
| `docs/plan_r5_runtime_switch.md` | 动转发层、runner / worker | R5-1～R5-3 用户"可以"；R1、R2 已改 |
| `docs/design_molink_leg.md` | 写 MOLINK 模块或改 `runtime/molink_force.py` | 用户 2026-11-05："明确 MOLINK 做起来 多个方法 都做起来"；路线 M1–M4、验证模板、版本号规则 |
| `docs/method_roadmap.md` | 选下一个采样方法 | 用户 2026-11-18 定的优先级：PBMetaD → OPES_METAD_EXPLORE → VES → OPES_EXPANDED（四项第一版都已做，两条腿） |
| `docs/design_pbmetad.md`、`docs/design_pbmetad_molink.md` | 动 PBMetaD | PB1–PB5、PM1–PM4 已定并实现（模块 0.8.7，contract §5.1b）。注意：PLUMED PBMETAD 的核**不拉伸**（PBMetaD.cpp:306–307），设计稿 §1 写的"与 MetaD 相同的拉伸核"不成立 |
| `docs/design_opes_explore.md` | 动 `sidecar/methods/opes_explore.py` 或 kind `opes_explore` | OE1–OE5 已定；两条腿、固定 SIGMA、单 walker（contract §5.1c） |
| `docs/design_ves.md` | 动 `sidecar/methods/ves.py` 或 kind `ves` | V1–V6 由 Claude 拟定（用户"你看看 如果设计不合理 拟定 给你handoff了"）；两条腿、1–3 维、单 walker（contract §5.1d） |
| `docs/design_opes_expanded.md` | 动 `sidecar/methods/opes_expanded.py` 或 kind `opes_expanded` | EX1–EX6 由 Claude 拟定（用户"是的"）；伞线 ECV 两条腿；多温度 / 多压强要能量通道，未做（contract §5.1e） |
| `docs/design_opes.md` | 改 `sidecar/methods/opes.py` 或 `opes_metad` | P1–P4 已定（2026-10-19）；contract §5.1，证据 `experiments/2026-10-20_opes/` |
| `docs/design_abf.md`、`docs/design_abf_2d.md` | 动 ABF | A1–A6、B1–B6 已定并实现（contract §5.2）；本地 PLUMED 没有 DRR action（boost_serialization off） |
| `docs/design_string.md`（+ `docs/archive/string_closeout_proposal_2026-10-22.md`） | 动 string 或 `sidecar/multi.py` | S1–S6 已定；S-V1、S-V4 通过，S-V2 待跑（`experiments/2026-10-21_string/`） |
| `docs/design_nonperiodic_tables.md` | 改 `PathBMetaD` 或 `sidecar/methods/metad.py` | N1–N4 已定（网格外夹取 + 读数时停止、INTERVAL、拒绝混合周期）；记有 OpenMM 样条端点 abort |
| `docs/design_async_checkpoint.md` | 改 `SegmentRunner._checkpoint` / 续跑路径 | C1 默认开、C2 state.json 紧凑、多 walker 也后台写；已实施 |
| `docs/design_steinhardt.md` | 动 q4 / q6 / local_q | A6 已完成；大 N 性能挂钩（用户 11-14 "给这个留一个挂钩 说这里可以挖"） |
| `docs/design_api_neighbor_list.md` | 动 `api.Job` 的邻居表键 | N1 = (a) 已实现（仅 MOLINK，进 run.json，不进身份） |
| `docs/design_v1_tool.md`（+ `docs/archive/DELIVERY_2026-10-27_v1_tool.md`、`docs/VALIDATION.md`） | 动 `runtime/api.py`、续跑检查或示例 | T1–T11 已实现 CPU 可测部分 |
| `docs/rmsd_path.md`、`docs/cv_gyrate_position_secondary.md`、`docs/cv_hydration.md` | 改对应 CV（`cv/protein.py`、`backends/torch/secondary.py`、`backends/torch/hydration.py`） | contract §1.2 / §1.3 / §1.4 |
| `docs/archive/design_neighbor_hydration.md`、`docs/archive/design_performance_repair_2026-11-01.md` | 查来历 | 11-01 / 11-02 的提案：性能修复 S0 候选做过正确性检查（STATUS ledger）；hydration 邻居表后来走 molink 邻居表（模块 0.7.0），TorchForce 侧筛选方案搁置 |
| `docs/PAPER_POSITIONING_2026-11-06.md`、`paper/manuscript.md`、`paper/author_notes.md` | 写论文 | 预印本 v1 Markdown 已于 2026-11-29 收口（覆盖 0.8.22、SERT + PTP1B、6 主表 6 主图 33 SI 表，见 `paper/PREPRINT_CLOSEOUT_2026-11-29.md`） |

- 各 Phase 的证据：`experiments/<日期>_<主题>/RESULTS.md`（入口见 `docs/STATUS.md`）。
- `docs/archive/OpenMM_ES_Plan.md`（v0.2）**已作废**，只作历史记录，不要按它实现；`docs/archive/design_review_2026-10-15.md` 是 v0.2 → v0.3 的审阅记录，查决定来历时读。

## PLUMED 与第三方源码（都在项目目录里，都不进 conda 环境）

- **禁止再编译 PLUMED**（用户 2026-11-10 原话："我否决 我禁止你 再编译一次plumed    上次已经为了plumed 单独搞了一个环境 然后你告诉我glibc"）。Claude 提议为 hydration 对照再编一份 portable PLUMED 时，用户说"那就不测它。 继续"，随后"因为这又出现了 无数台机器编译无数次 plumed 的 问题了甚至不缓解切愈演愈烈"。**现有的 PLUMED 构建只有这几份**：
  - **`experiments/2026-11-16_plumed_all/plumed_all/` + `build_all/`（openmm-plumed）：2026-11-16 用户授权的唯一一次重编**（"你就给我一个 通用版本的plumed …" → "那就是给他补上 。。。补上all"；同日"你再给我折腾glibc 我和你没完"）。配方 = 10-31 portable 原样 + `--enable-modules=all`：opes / adjmat / symfunc 都有，最高要求 GLIBC_2.27，无 MPI。183 和 fulda 上实际跑过 OPES_METAD + CONTACT_MATRIX，PTP1B 基准（1120-04）的 PLUMED 腿也用它；PBS 节点上尚未实跑。证据 `experiments/2026-11-16_plumed_all/RESULTS.md`。**PLUMED 对照优先用这份。**
  - `plumed4dev/`：PLUMED 2.10，用户自己编译，mpi on，有可选模块（如 `adjmat`）。运行前设 `LD_LIBRARY_PATH=$PWD/plumed4dev/lib`。要 GLIBC_2.43 / 2.44 和 MPI：在 180 上报 `CPU ISA level is lower than required`（2026-10-18 实测）；181 能跑；183 与 181 同环境（用户 2026-11-20 "181 和 183 完全 复刻的机器 环境一样"），用户当天给 183 补装 `lapack` 后 `plumed info --version` = 2.10，只核对了能启动，没在 183 上跑过对拍测试。要用 `plumed driver` 的测试（`tests/plumed_driver`、`tests/metad`、`tests/opes` 里的 PLUMED 对照）不要放到 180 上跑。
  - `experiments/2026-10-30_openmm_plumed/plumed_portable/` + `build_portable/`（openmm-plumed）：10-31 用 openmm_dev 的 conda gcc 编，fulda / PBS 节点上都能跑；**只有默认模块**，`CONTACT_MATRIX` 这类 `adjmat` action 没有（2026-11-10 实测报错）。
  - `experiments/2026-10-30_openmm_plumed/build/`：openmm-plumed 链接 `plumed4dev`，只在 181 上能用。
- 要做 PLUMED 对照，先用要跑的那台机器上的那份构建实际跑一下输入（不是 `strings` / 读源码）；现有构建里没有的 action 就不做这项 PLUMED 对照，报告给用户。
- `plumed driver` 做离线数值验证；性能对照用 openmm-plumed（用户 2026-10-30 授权），不用 `plumed benchmark`（理由见设计稿 §12）。多 walker 对照用 `mpirun --oversubscribe -np N plumed4dev/bin/plumed driver --multi N`（`METAD ... WALKERS_MPI`，系统的 `/usr/bin/mpirun`），封装在 `diagnostics/plumed_driver.py` 的 `metad_replay_multi`。
- PLUMED 写法上的坑（contract §1.1）：COORDINATION 用 `R_0= NN=` 关键字会自动加 D_MAX，要精确对应用 `SWITCH={RATIONAL ...}`；openmm-plumed 只在 step 号变化时调 PLUMED update，对拍前要 `setStepCount`。
- **`/home/ruigengji/plumed-2.10.1`**：PLUMED 上游源码，用来查语义。CV 在 `src/colvar/`，bias 在 `src/bias/`，OPES 在 `src/opes/`。
- **`./mlcolvar/`**：mlcolvar 上游源码，**只作参考**。用户有意没装，因为依赖冲突：要求 `pydantic<2`，环境里是 2.13.5；要求 `scikit-learn<1.8`，环境里是 1.9.0；另外缺 `lightning`、`KDEpy`。用户 2026-10-20 定了：ML-CV 以后从其他项目接入，这个项目里不做训练，MD 这边只用导出的 TorchScript 模型。

## 测试

`PYTHONPATH=src:/home/ruigengji/molink python -m pytest tests/<子目录> -s -p no:cacheprovider`，只跑和改动相关的子目录；或按验证矩阵分组一键跑：`tests/run_matrix.sh {cpu|plumed|gpu|crash|all}`（组 = 每个测试文件的模块级 pytest 标记，表在 `docs/VALIDATION.md`，日志写 `tests/_out/matrix_<日期>_<组>.log`）。测试产物写在 `tests/_out/`。Sidecar 测试会在 `/dev/shm/om_es-<user>/` 下建工作目录，正常结束时自动删除。

耗时（2026-10-16 起的旧记录，181，NFS 空闲；NFS 负载高时可能慢几倍；`tests/molink`、`tests/analysis` 等后来加的子目录没有记）：

| 子目录 | 内容 | 耗时 |
|---|---|---|
| `tests/api`（2026-10-27 实测 yayoi） | api.Job 验收：tamper 矩阵、run.json/identity.json、多 walker 启动器、ala2 loader 冒烟、MetaD 经 api（CPU） | 约 40 s |
| `tests/metad`（2026-10-20 全量实测 12.8 分钟，比下面估的慢一倍多） | `test_metad_grid.py`（不用 GPU，要 `mpirun`）约 1 分钟（有一次 2.7 分钟）；`test_metad_nonperiodic.py`（Reference 平台，不用 GPU，解析双阱，要 `plumed4dev`）约 30 s；`test_metad_runner.py`（GPU，10 组 ala2 小跑）约 2.5 分钟；`test_metad_multiwalker.py`（GPU，10 次启动 2 个 walker 进程）约 2 分钟 | 约 6 分钟 |
| `tests/sidecar` | GPU，8 次 ala2 小跑 | 约 2 分钟（NFS 负载高时到 13 分钟） |
| `tests/protocol` | 不用 GPU、不 import torch，含 3 个假 walker 的多 walker 测试 | 约 40 s（NFS 负载高时到 5 分钟） |
| `tests/ensemble` | Reference 平台系综测试 | 约 5 分钟 |
| `tests/plumed_driver` | 含 RMSD / PATHMSD 对照（CUDA double） | 约 1 分钟 |
| `tests/opes` | `test_opes_replay.py`（不用 GPU，要 `plumed4dev`，只能在 181 上跑）约 45 s；`test_opes_runner.py`（Reference 平台，解析双阱，含 PLUMED 重放）约 3.3 分钟（2026-10-20） | 约 4 分钟 |
| `tests/eabf` | 估计量（不用 GPU）+ Reference 平台解析双阱 runner（2026-10-20） | 约 30 s |
| `tests/string` | `test_string_core.py`（numpy，零温 string）约 3.3 分钟；`test_string_md.py`（Reference，4 个 walker 进程，启动 4 次）约 1 分钟（2026-10-21） | 约 4.5 分钟 |
| `tests/analysis` | `opes_dg`（181 CPU，2026-11-23 实测 7 passed） | 约 5 分钟 |
| 其余子目录 | | 各 < 30 s |

## 体系

- **ala2 只用来冒烟和开发时查正确性**（用户 2026-10-15），用 openmmtools 自带的 `data/alanine-dipeptide-explicit`（prmtop/crd，PME），不自己建体系。
- **性能账本的大体系（用户 2026-10-28 "可以。"）**：用环境里现成的标准体系 DHFR（openmmtools `data/dhfr/JAC.prmtop`，23,558 原子）和 Src 激酶（openmmtools `data/src-explicit/system.xml` + `state.xml`，56,627 原子；用户同意时 Claude 误报为 113,256，是把 NonbondedForce 的粒子也数进去了，2026-10-28 更正），不另建。
- **SERT**（借来的 OuterUS 体系，111,510 原子）：11-16/17 同卡 OPES 对比，已进稿件。
- **PTP1B**（当前应用；用户 2026-11-20 "我们有先有的酶可以验证代码正确性  之后在做 PTP1B"）：1SUG / 2CM2，残基 2–284，48.6k 原子，amber99sbildn / TIP3P，`experiments/2026-11-22_ptp1b_system/`；缺 α7，用户说可以用 MODELLER 补（"ooi 我本地又modular 也可以补"）。


## 环境细节（版本核对、上游情况）

| 环境 | 生产？ | 版本（2026-10-15 只读核对） | 用途 |
|---|---|---|---|
| `openmm_dev` | **是**（2026-10-07 用户定的，不许动） | py3.12，openmm 8.5.2，openmm-torch 1.5.1（只有 `TorchForce`），pytorch 2.12.0（cu129），pyzmq 27.2.0（libzmq 4.3.5） | 本项目的主环境，Claude 在这里施工 |
| `/home/canna/miniforge3/envs/openmm_dev`（180 本地盘，NFS 挂到 fulda 的 `/home/canna`；2026-11-20 用户挂上） | **按生产对待，只读**（用户 2026-11-20 "你这里也是"，指和 molink 一样只读）；包由用户装（11-20 用户补装 pyzmq 27.3.0、pytest-xdist 3.8.0） | openmm_dev 的复制品（molink 实测：OpenMM 8.5.2 同一提交，py3.12.13；torch 2.12.0、openmmtorch、openmmtools 0.26.0、mdtraj 1.11.1、pytest 9.1.1） | fulda 上跑测试 / 作业用它的 python（用户 11-20 "走 canna"），绕开 NFS 上 openmm_dev 导入卡 D 状态；代码、构建、`PYTHONPATH` 照旧 |
| `openmm_8.6_dev` | 现在不是。**等 openmm-torch 正式发布带 `PythonTorchForce` 的版本后，它转为生产环境**（用户 2026-10-15）。任何时候都不许动（CUDA 13.4 是用户锁定的） | py3.14，openmm 8.6.1，jax 0.11.2，没有 torch / openmm-torch | 现在不用。181 的驱动是 580.178.04，最高只支持 CUDA 13.0，所以这台机器上没法用它做 GPU 开发 |

激活方式：
```bash
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba; export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh; mamba activate openmm_dev
```
在 openmm_dev 里 `import torch` 很慢（以前实测超过 2 分钟），命令要放后台或加长超时。

**我不装任何包**，dry-run 也不跑。缺什么只报告给用户。

上游情况（2026-10-15 查过）：
- `PythonTorchForce` 只在 openmm-torch 的 main 分支上，没有进任何 release。conda-forge 上 openmm-torch 最新还是 1.5.1，构建都钉在 `openmm <8.6`。
- conda-forge 上 openmm-plumed 只支持到 `openmm <8.5`。

## 已通过的门

- **G0 是用户批准的强制门**：路径 B（`TorchForce → CustomCVForce → Tabulated Bias`）不通过，Phase 3 的 MetaD 就不能开始。**2026-10-15 已通过**（`experiments/2026-10-15_G0/RESULTS.md`）。
