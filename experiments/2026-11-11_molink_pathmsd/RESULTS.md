# MOLINK 腿 A3：PATHMSD s / z（ost_geom_bias 0.8.0，cv_kind 12）（2026-11-11，181 / 2080 Ti）

方案：`docs/design_molink_leg.md` §3.2 的 A3（= §3.1 的 R2）。用户原话：2026-11-11 "好了看 handoff 然后继续干"（交接 §4 下一步第 1 条是 A3）。

**状态：正确性完成（181）；5090 计时完成（fulda，用户 2026-11-11 "跑"）。**`build/molink/` 已换成 0.8.0**（见末节）。**

## 语义（和 TorchForce 腿相同，contract §1.2，`docs/rmsd_path.md`）

帧 k = 1..F，每帧一个 OPTIMAL、squared 的 MSD d_k（各帧自己的 align / displace 权重，归一、按 align 权重求中心；CV 用 PBC 且原子 > 1 时链式接整体）；
p_k = e^{−λ(d_k − d_min)} / Σ_j e^{−λ(d_j − d_min)}，s = Σ k p_k，z = −(1/λ) ln Σ_k e^{−λ(d_k − d_min)} + d_min。
导数：ds/dd_k = −λ p_k (k − s)，dz/dd_k = p_k；dd_k/dx 和 R1 rmsd 相同（w′ = w 时旋转视为常数，w′ ≠ w 时 PLUMED 的一阶微扰）。

## 实现

| 部分 | 做法 |
|---|---|
| 帧 | 每个路径块（原子、链式标志、帧、权重相同）展开成 F 个 MSD 条目，排在 RMSD / gyrate 条目之后，复用 msdKernel（每条目一个 block）。同一条路径的 s、z 两个 CV 共用一个块（Python 侧按 CVSet 的 MSDBlock 键去重） |
| 条目标志 | optimal / squared / whole / 旋转项原来按 CV 存在 PairParams 里（kMaxCV 个），改成每条目 4 个 int 的 device 数组 `msd_flag` |
| 值 | `pathKernel`：每个路径 CV 一个 block、线程 0 按帧顺序算 d_min、指数和、s 或 z，ds/dd_k 写进 scratch `path_coef` |
| 力 | geomBiasKernel 把 kind 12 当作 sum CV（读 pair_s、写 pair_dEds）；之后 `pathGradKernel`：每个帧条目一个线程，按路径 CV 顺序累加 dE/ds · ds/dd_k，写进 pair_dEds[n_cv + 帧条目]；pairForceKernel 照常按行收集 |
| partials 布局 | 帧条目的 partials 放在 hydration 分块之后（`fent_part0`），sum CV 的 partial 区间保持连续（见下"第一次跑"） |
| 配置键 | 每个路径 CV：`path_cv`、`path_blk`、`path_lambda`、`path_z`；每个块：`pblk_n`、`pblk_nf`、`pblk_whole`；拼接：`pblk_atoms`、`pblk_ref`（F × n × 3）、`pblk_align`、`pblk_displace`（F × n）。没有这些键时 0.7.0 的配置不变 |
| 确定性 | 无原子操作，求和顺序固定 |

ptxas（sm_75，`ptxas_sm75.log`）：pathKernel / pathGradKernel 栈 0；msdKernel 仍 128 寄存器、栈 256 B；PairParams 17.3 KB（< 32 KB）。

改了的文件：`src/om_sampling/backends/molink/ost_geom_bias.cu`（0.8.0；改前 `ost_geom_bias.cu.0.7.0`）、`src/om_sampling/runtime/molink_force.py`（`PATH_KINDS`、`_path_entries`；改前 `molink_force.py.0.7.0`）、
`tests/molink/test_molink_pathmsd.py`（新，21 个测试）；旧测试：`test_molink_geom.py::test_refusals`（pathmsd 现在有模块了，改用一个编出来的 kind 直接测组装器的拒绝分支）、
`test_molink_rmsd.py`（删掉 `test_pathmsd_refused`，越界 cv_kind 12 → 13）、`test_molink_groups.py`（越界 cv_kind 12 → 13）。

## 结果（`tests_path_181_v2.log`：21 passed）

| 检查 | 结果 |
|---|---|
| DHFR（周期）：路径 p（120 CA，5 帧，s 和 z 共用一个块）、路径 q（354 重原子 > 256，4 帧，align ≠ displace）、一个 rmsd（条目在帧之前）、coordination、hydration（分块在帧之前）；12 组坐标 s 从 1.01 扫到 4.99 | MOLINK mixed / double vs TorchForce double：E 1.7e-5（界 1.4e-4），F 1.6e-3（界 6.1e-3）；读数 vs numpy 1.7e-13；5/5 次逐位相同 |
| 路径 B：2D metad 表在 (s, z) 上，PathBMolink vs PathBMetaD | E 1.1e-8（界 4.4e-8），F 3.1e-7（界 8.9e-7） |
| 跨晶胞面（三斜盒，8/8 帧有粒子被平移到其它晶胞面） | E 7.4e-6（界 3.4e-5），F 1.4e-5（界 3.1e-5）；读数 vs numpy 4.0e-15 |
| 边界情形（非周期、CUDA double、两条腿都喂模块看到的 float32 坐标）：1 帧、坐标在某帧上、4 帧相同、λ × 1000（远帧 p 下溢为 0）、align ≠ displace | 能量差 0–7.1e-15（界 1e3 eps64）；力差 ≤ 4.7e-7（界 2·eps32·max\|F\|：ABI 的力缓冲区是 float32，每个分量最多舍入三次）；1 帧时 s 精确为 1 |
| 报错路径（15 条） | 每条按原因字符串核对 |
| SegmentRunner 续跑（s 上的 umbrella + schedule、z 上的 upper wall，周期盒） | 600 步一次跑完 vs 300 + 新 Context 续到 600：位置、速度、colvar 逐位相同 |

界 = 3 × TorchForce（或 PathBMetaD）自己 mixed vs double 的差 + 1e3 eps（同 M1–A2），边界情形除外（见表）。

### 第一次跑（`tests_path_181_v1.log`：19 passed，2 failed）

1. **DHFR 对拍能量差 40（真 bug）**。逐个 CV 单独放进模块都一致（`diag_dhfr.py` / `.log`）。原因：pairReduceKernel 按 `pcv_first[k] .. pcv_first[k+1]` 求和，最后一个 RMSD CV 的结束位置就是 hydration 分块的起点；v1 把帧条目的 partials 紧接在 RMSD 之后、hydration 之前，没有 hydration 时最后一个 rmsd 把所有帧的 MSD 也加了进去。
   v2 把帧的 partials 挪到 hydration 分块之后，只改了这一处，同一测试通过（另在 DHFR 用例里加了一个 hydration CV，覆盖"hydration 分块在帧之前"的布局）。
2. **边界情形的力差 1e-7 超过我定的 1e3 eps64 界（界错了）**：能量逐位相同，力差来自 ABI 的力缓冲区是 float32。界改为按 float32 舍入推出的 2·eps32·max|F|（理由写在测试注释里）。

## 回归

整个 `tests/molink` 在 `build_v2`（0.8.0）+ molink `np-20261110T155946` 上：**105 passed，0 failed**（`tests_molink_all_181_v2.log`，181，330 s）。

## 计时脚本冒烟（181，2080 Ti，2 轮 × 200 步，只用来跑通脚本，不作性能结论）

`compare_path.py` / `run_compare.sh`（照 11-08 `compare_rmsd.py`：DHFR mixed、所有 Context 并排、每轮随机顺序、和同轮 base 配对相减；
用例 pathca5 = 159 CA 5 帧、pathca20 = 159 CA 20 帧、pathh5 = 1268 重原子 5 帧，s 和 z 都加 harmonic；腿：TorchForce 路径 A（graphs 开）、MOLINK、openmm-plumed `plumed_portable`）。
输出 `smoke_181/`，exit 0。**三条腿在 crd 的 bias 能量差 ≤ 2.1e-7 kJ/mol**（pathca5 1.35e-7、pathca20 6.8e-8、pathh5 2.1e-7；PLUMED 的 PATHMSD 是独立实现，读同样按 Å %8.3f 取整的参考帧）。

## 5090 计时（fulda，2026-11-11 20:03–20:09；用户："跑"）

`run_compare.sh run_fulda --rounds 10 --steps 2000`（PID 599497，`pids_fulda.txt`；模块 `build_v2/`，molink `np-20261110T155946`）；DHFR 23,558 原子、mixed，
10 轮 × 2000 步，和同轮 base 配对相减，bootstrap 95 %。开跑前 fulda load 0.00、GPU 0 %、2 MiB；三种线程数 exit 0，跑完进程已退出。
base 0.1414–0.1416 ms/步。三条腿在 crd 的 bias 能量差 ≤ 2.1e-7 kJ/mol（同冒烟）。输出 `run_fulda/`（`compare_t{1,8,16}.log/.json`、`t*.out`、`env.txt`）。

每步额外开销（ms/步；s 和 z 两个 CV 都加 bias）：

| 用例 | MOLINK | TorchForce 路径 A（graphs 开） | openmm-plumed 1 / 8 / 16 线程 |
|---|---|---|---|
| pathca5（159 CA，5 帧） | **+0.043** [0.0425, 0.0431] | +0.537 | +0.170 / +0.171 / +0.162 |
| pathca20（159 CA，20 帧） | **+0.053** [0.0524, 0.0531] | +0.560 | +0.178 / +0.201 / +0.213 |
| pathh5（1268 重原子，5 帧） | **+0.083** [0.0824, 0.0830] | +1.250 | +0.212 / +0.237 / +0.263 |

- MOLINK 比 TorchForce 快 12.5× / 10.6× / 15×，比 PLUMED 最快的线程数快 3.8× / 3.4× / 2.6×。
- 和 R1 同卡单帧 RMSD 比（11-08：159 CA +0.040，1268 重原子 +0.077）：5 帧路径只多 +0.003 / +0.006，20 帧多 +0.013。帧是并行的 block（每帧一个），所以帧数对开销影响小。
- PLUMED 多线程没有变快（8 / 16 线程反而略慢），和 11-08 RMSD 的情况一样。

## 没做

- 和 `plumed driver` 的 double 精度直接对拍（R1 起就留着的那一项）；上面只有 mixed Context 里 bias 能量的三腿对照。

## 未确认（Claude 推断）

- 帧多时（例如 F ≥ 100）pathKernel 单线程按帧循环的耗时：没测；F = 20 在冒烟里能跑通。

## `build/molink/` 换成 0.8.0（用户 2026-11-11 "可以"，回答"要把 `build/molink/` 换成 0.8.0 吗？"）

20:19 换，0.7.0 备份在 `build_molink_0.7.0_backup/`，`cmp` 与 `build_v2/` 相同。换后默认路径（旧 molink 构建 `ldr-20261104T163859`，`run_tests_181_default.sh`）整个 `tests/molink`：
**97 passed，8 skipped，0 failed**（`tests_molink_all_181_build_molink_080.log`，6 分钟）；8 个 skipped 是邻居表测试（旧构建没有 `addNeighborList`）。
