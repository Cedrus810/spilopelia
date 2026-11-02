# 2026-11-02 · strict 下 Sidecar 等待的分解与 OPES 整表重算修复（181，2080 Ti）

依据：`docs/design_performance_repair_2026-11-01.md` §4.1 作业层的 `T_wait_exposed`、§3 P6/P7、§5 R4。用户 2026-11-02："那么 开修（ 本来侧边车 理论上不应该耽误时间啊"。
起因：2D OPES 冒烟（`2026-11-02_hydration_chi1_opes`）里，每次 RESULT 的等待从 1 个 kernel 时的 0.011 s 涨到 11 个 kernel 时的 0.047–0.050 s。

## 比的是什么量

strict 模式下 MD 在每个更新边界暴露在关键路径上的时间：从 `step(1)` 返回、开始等 RESULT，到新表提交完。参考值是同一次运行里各阶段的单调时钟（MD 与 Sidecar 在同一台机器上，`time.monotonic` 跨进程可比），不和别的卡、别的运行比。

## 埋点（默认关）

环境变量 `OM_ES_TIMING=1` 时：Sidecar 把每个更新样本的时间戳留在内存里，退出时写 `<durable dir>/timing.jsonl`；MD 每次等到的 RESULT 写一行 `<outdir>/md_timing.jsonl`。不设就什么都不变（`worker.py` / `openmm_torchforce.py` 的 `TIMING`）。分析脚本 `analyze_timing.py`。

## 冒烟（`smoke_timing.py`，`run_timing/`，`analyze_timing.log`）

ala2，φ/ψ 二维 OPES（周期，表 211 × 111 = 23,421 点，与水合 × chi1 同规模），strict，segment 500，30,000 步 = 60 次更新，CUDA mixed。
**GPU 与别的窗口共用**：另一个窗口的 `torsion_ncmc.py diagnose`（PID 4122382，不是我的，没动）同时在卡上，GPU 约 30 %。MD 一侧的步长和提交时间受它影响；Sidecar 一侧是 CPU。
总等待 8.0 s / 运行 145 s；setup 295 s（import torch，NFS，已知）。

每次更新（ms），后半段 30 次的中位数，此时 kernel 中位 43.5：

| 阶段 | ms | 说明 |
|---|---|---|
| `step(1)` 返回 | 1.2 | D1 留给 Sidecar 的全部余量 |
| MD 等待（wait_start → RESULT 解码完） | **117.5** | |
| ├ IPC 入 + 解码 + ACK + 排队 + on_sample | ~1.5 | |
| ├ **prepare（OPES 整表重算 + 转 list）** | **91.7** | 1 个 kernel 时 11.0，~50 个时 98–126：随 kernel 数线性涨 |
| ├ I/O 线程发送（JSON 编码 ~300 kB） | 24.4 | 1 个 kernel 时 10.9 |
| └ IPC 出 + MD 解码 | 5.4 | |
| MD 提交（`set_values` + `updateParametersInContext`） | 13.0 | 不算在 wait 里，但同样在关键路径上 |

合计约 130 ms / 500 步 ≈ 0.26 ms/步（2080 Ti 上 ala2 本身约 1.45 ms/步），且随 kernel 数线性增长。

## 修复：OPES 表只在每个 kernel 的截断盒内求值

`sidecar/methods/opes.py` `grid_values`：原来每次更新都算"全部网格点 × 全部 kernel"（contract §5.1 Limits 记过）。kernel 在截断（|d/σ| ≥ cutoff）外严格为 0，所以每个 kernel 只需在以它所在格子为中心、每轴 ceil(cutoff·max σ_i/dx_i) 个格点的盒子里求值（周期轴回绕；盒子大到会绕回自己时取整轴）。每个点按 kernel 顺序累加（`np.bincount`，顺序累加），表仍是 kernel 列表的确定函数，所以续跑重建出的表逐位相同。规范状态、合并判据、Zed、高度都不经过这段代码，没动。

检查（`check_grid_values.py` / `.log`，量 = 网格点上的 V，kJ/mol；参考 = 旧代码（同公式、不同求和顺序）和直接对 kernel 求和（PLUMED 的 V））：

| 状态 | kernel | 新 vs 旧，所有点 max \|ΔV\| | 新 / 旧 vs 直接求和（3000 点） | 旧 → 新耗时 |
|---|---|---|---|---|
| A ala2 周期 2D（本冒烟终态） | 55 | 3.6e-15（98.4 % 的点逐位相同） | 3.6e-15 / 3.6e-15 | 67.7 → **1.2 ms** |
| B 水合 × d(N,CG) 非周期 2D（11-02 冒烟终态） | 11 | 3.6e-15（99.4 %） | 1.8e-15 / 1.8e-15 | 4.6 → 0.44 ms |

噪声尺度：|V|max·eps64 = 4.4e-15，差别都在它以内，即舍入级。新旧离直接求和一样近。

`tests/opes`：15 passed，4 分 10 秒（`tests/_out/opes_2026-11-02_gridbox.log`；含 PLUMED 重放、表 vs 直接求和、strict == 本地 lag-1 参考逐位、MD 崩溃续跑逐位）。

## 还剩什么（没修）

- **JSON 编码**：运行中 24 ms，同一张表离线只要 7.2 ms（`encode_check.log`，297 kB）；多出的约 17 ms 原因没查（猜 Sidecar 进程内线程争 GIL，未核实）。
- **MD 提交 13 ms**：`set_values` 里两次转 float list、和当前表逐项比较、`setFunctionParameters`、`updateParametersInContext`；各占多少没拆。
- **结构性下限**：strict + D1（hill b 从 b+1 生效，对齐 PLUMED）时，Sidecar 只有一步（这里 1.2 ms）的余量，其余计算、传表、提交都暴露在关键路径上，只能压小，躲不掉；要藏起来只能用 async-lagged（另一种时序，结果要注明）。
- 修复后在真实运行里的复测**没做**（只有离线计时 + 测试）。

## 修复后在真实运行里复测（2026-11-02 15:37–15:39，181，用户："你做的是 我们自己的Sidecar"）

同一脚本、同一配置（`smoke_timing.py 30000 run_timing_after`，`analyze_timing_after.log`），GPU 这次空闲（修复前那次与别的窗口共用）。
总等待 8.00 s → **2.69 s**（60 次更新）。kernel：修复前终态 55、修复后 59（同样 60 次沉积，合并情况不同）。

后半段 30 次更新的中位数（两次的 kernel 中位数恰好都是 43.5）：

| 阶段 ms | 修复前 | 修复后 |
|---|---|---|
| MD 等待 | 117.5 | **40.2** |
| prepare（表） | 91.7 | **9.0**（1 个 kernel 时 6.5，58 个时 11.3：基本不再随 kernel 数涨） |
| JSON 编码发送 | 24.4 | 24.9 |
| IPC 出 + MD 解码 | 5.4 | 5.5 |
| MD 提交 | 13.0 | 13.4 |
| `step(1)` 余量 | 1.2 | 1.2 |

读法：原来的问题（prepare 随 kernel 数线性增长、占等待的 78 %）在真实运行里不再出现；每次更新暴露在关键路径上的时间约 130 → 54 ms
（等待 + 提交），每 500 步一次 ≈ 0.11 ms/步。剩下的大头是 JSON 编码（25）、提交（13）、prepare（9）、解码（5.5）。
运行中各阶段比离线慢约 3 倍（prepare 9 vs 离线 ~3，表 1.2 + 转 list 1.7；编码 25 vs 离线 7.2），在修复前后一致，原因没查。
（猜：Sidecar 两次更新之间空闲约 0.6 s，CPU 降频 / 休眠；或线程争 GIL。未核实。）MD 一侧 ala2 的步速两次不可比（修复前 GPU 有别的作业）。
