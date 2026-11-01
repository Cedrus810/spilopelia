# 2026-11-01 · 性能修复 S0（部分）：候选盘点与正确性 / 捕获验收，181（2080 Ti）

依据：`docs/design_performance_repair_2026-11-01.md` §6 S0、§5 R1/R2。用户 2026-11-01："反正你就负责慢慢修不同意的 你就协商 原因然后不修那条"。
这里只做 S0 中不占目标卡的部分；**没有任何计时结论**（2080 Ti，且本轮不测吞吐）。同机重测 base/native/trivial/A/B 需要 4090/5090，未做。

## 快照与候选盘点

- 源码快照：`src_snapshot/om_sampling/`（不含 `__pycache__`），各文件修改时间：`src_mtimes.txt`。
- 候选 1（`backends/torch/cvset.py`，11-01 00:50）：相对 `experiments/2026-11-01_perf_repair/cvset_before.py`，pair CV 没有 cutoff 时跳过
  taper 分支，pair 恒等映射时跳过 index_select；POSITION 从逐分量 Python 循环改成一次批量 gather。
- 候选 2（`backends/torch/rmsd.py`，10-31 23:10）：align = displace 等权时用 repeated squaring（`lowest_eigvec4`，30 次）只求最低特征向量；非等权仍用 Jacobi。
- `secondary.py` 与 `perf_repair/secondary_before.py` 逐字节相同（`diff -q` 无输出）；SS optimal 经 `segment_msd` 走候选 2。

## 测试（`tests_candidates.log`，`tests/torch_backend` + `test_rmsd_plumed` + `test_gyrate_position_ss_plumed`）

41 passed，4 failed。逐项根因：

| 失败 | 根因 | 证据 | 处理 |
|---|---|---|---|
| `test_hotpaths::test_position_batch_values_and_forces[False-flags0/2]` | **测试错**：`use_pbc=False` 时给 numpy 参考传了 `box=None`，没传 `use_pbc=False`（默认 True），参考对 None 做最小镜像而崩溃；CVSet 的值从未被比较 | traceback 停在 `reference.py:12` | 测试补 `use_pbc` 参数，6 组全过（`tests_hotpaths_fixed.log`） |
| `test_hotpaths::test_uncut_pairs_values_and_forces[float64-shared]` | **测试的 FD 截断误差超过阈值**：中心差分残差 = 392·h²（h 从 1e-3 到 3e-6 系数不变），h=1e-5 时 3.9e-8 > 1e-8；梯度本身正确：5 点差分残差按 h⁴ 下降到 1.1e-11（h=1e-4）；改后与 `cvset_before.py` 梯度逐位相同 | `diag_failures.log` B 段 | 测试改 5 点差分 h=1e-4，阈值 1e-8 不变；通过 |
| `test_rmsd::test_rigid_motion` | 见下节 C：**已知限制，未修复**；按用户 2026-11-01 决定改测试调用方式并补回归 | `diag_failures.log` C 段、`diag_leak.log`、`diag_eigvec.log`、`repro_*.log` | 见 C |

### C：等权 RMSD/PATHMSD 在"带 grad 调用之后、no_grad 之外的普通调用"里，输出被标成 requires_grad（已知限制，未修复）

- 只出现在等权（squaring）分支：单 CV 模型 ro / ps / pz 先带 grad 调 3 次，再用普通输入调用，输出仍 `requires_grad=True`；非等权（Jacobi）的 rw / qs / qz 不出现；
  在 `torch.no_grad()` 里调用不出现（`repro_requires_grad_leak.log`）。单独调用 scripted `lowest_eigvec4`（带 grad 6 次再普通 3 次）也不出现（`diag_eigvec.log`）。
- 与图执行器优化有关：每种设置单独起进程、在任何 scripted 代码运行前设定时，默认泄漏，关 profiling executor 或 `_set_graph_executor_optimize(False)` 不泄漏
  （`repro_executor_modes.log`）。**更正**：本文件早先写的"关掉 profiling executor 不出现"依据的是全模型的一次运行，那次在 executor 开着时也没泄漏，不能区分；
  同一进程里中途关 executor 仍然泄漏（已建好的执行器不变）。机制没追到 TorchScript 源码。rmsd.py docstring 记的 no_grad + clone（10-31）没有消除它，docstring 已改成"已知限制"。
- 在已测的输入与运行路径上未发现力错误：一次泄漏输出的 autograd 图遍历没有找到叶子；单 CV ro 带 grad 调用 4 次，scripted 与 eager 梯度逐位相同（`diag_leak.log`）；
  新回归 `test_alternating_grad_modes`（eager / scripted / frozen，带 grad → no_grad → 带 grad，7 个 CV）值相同、梯度与 eager 差 ≤ 1.1e-16；GPU 探针见下节。
  这不推广到未测的输入或调用方式。
- 运行路径：`openmm_torchforce.py:134` 读数在 `torch.no_grad()` 内；`:151` metric 与 TorchForce 都是带 grad 的调用。不加 no_grad 的普通调用不受支持（contract §1.2），报错保留不掩盖。

**处理（用户 2026-11-01 决定）**：`test_rigid_motion` 在 `no_grad()` 中求值并断言 `requires_grad=False`、`grad_fn is None`，不变性容差不动；新增
`test_alternating_grad_modes`（容差沿用 `test_frozen_module_same_gradient` 的 1e4 eps64 下限），已有差分检查保留；contract §1.2 记为已知限制（触发条件、
受支持的调用方式、复现脚本、环境版本），不全局关 profiling executor。`test_rmsd.py` 7 passed（`tests_rmsd_fixed.log`）。**S0 正确性验收的这项阻塞据此关闭；
目标卡计时未做，候选的性能采用未批准。**

## GPU 捕获探针（`capture_probe.py`，日志 `capture_probe.log`，数据 `capture_probe_20261101_181412.json`）

DHFR（JAC，23,558 原子），真实 path A TorchForce（force group 1），CUDA。每个配置建三个 Context：mixed graphs 开 / mixed graphs 关 / double graphs 关；
在起始帧 P0 和 graphs 开的 Context 跑 200 步得到的 P1（再 setPositions 到三个 Context）比较 group 1 能量与力。kernel 数 = frozen CUDA float32 模块一次前向 + 坐标反向。

| 配置 | P0 graphs 开 vs 关 rel dF | P1 graphs 开 vs 关 rel dF | P1 mixed vs double rel dF | P1−P0 能量 | 有限 | kernel 改后 / 改前 | scalar readback |
|---|---|---|---|---|---|---|---|
| RMSD 等权（159 CA） | 0 | 0 | 3.0e-6 | −0.30 | 是 | 212 / 1099（强制 Jacobi） | 0 |
| RMSD 非等权 | 0 | 0 | 3.2e-6 | −0.30 | 是 | 1097 / — | 0 |
| PATHMSD 3 帧 | 0 | 0 | 5.0e-6 | −4e-4 | 是 | 234 / 1120（强制 Jacobi） | 0 |
| ALPHARMSD drmsd | 8.4e-9 | 2.7e-8 | 1.2e-6 | −460 | 是 | 82 / — | 0 |
| ALPHARMSD optimal | 5.8e-8 | 1.5e-8 | 1.1e-6 | −555 | 是 | 206 / — | 0 |
| POSITION 6 分量（pbc 混合） | 0 | 0 | 5.6e-8 | −0.15 | 是 | 44 / 186（cvset_before） | 0 |
| coordination 900 对无 cutoff | 2.2e-7 | 2.6e-7 | 2.5e-6 | −1.75 | 是 | 55 / 70（cvset_before） | 0 |

读法：graphs 开与关在 P0、P1 都一致（逐位或 float32 舍入级），P1 能量变了仍一致 → replay 读的是新输入；mixed 与 double 的差在 float32 噪声量级；
没有 scalar readback。kernel 数只是解释，是否采用由目标卡上的积分/作业层计时决定（设计 §5 R1）。
"改前"的 RMSD/PATHMSD 是把 `any_neq` 强制为 True、走 Jacobi 的 q0（即 10-31 之前的等权路径），不是保存的旧源码。

## 同机重测（非目标卡）：yayoi37，RTX 5080，PBS 作业 22230（`pbs_yayoi37.zsh`，`yayoi37_5080/`）

用户 2026-11-01 给了空节点 yayoi37。设计稿的目标卡是 4090/5090，**RTX 5080 不是**：本节只作定位/反例，不算 S0 目标卡验收。
`ledger_protein.py`（10-28 账本同一脚本），DHFR 23,558 原子，CUDA mixed，10 轮 × 2000 步，轮换，配对 base，bootstrap 95 %；当前源码（`src_snapshot/`）。
fulda 的 5090 当时被 CC-MACE 训练（PID 3625568，GPU 79 %，22 GB）占用，没跑。

| 配置 | ms/步（中位） | 额外开销 [95 %] |
|---|---|---|
| base | 0.1822 | — |
| 原生 φ/ψ（CustomCVForce） | 0.2031 | +0.0209 [0.0208, 0.0210] |
| 平凡 TorchForce，graphs 开 / 关 | 0.3302 / 0.3740 | +0.1479 [0.1478, 0.1480] / +0.1839 [0.1774, 0.1904] |
| 路径 A φ/ψ，graphs 开 / 关 | 0.4190 / 1.1361 | +0.2366 [0.2364, 0.2368] / +0.9162 [0.8861, 0.9460] |
| 原生 2D 表 / 路径 B φ/ψ | 0.2025 / 0.6433 | +0.0204 / +0.4609 [0.4605, 0.4612] |
| 路径 A OPTIMAL RMSD（159 CA，等权 → squaring） | 0.6640 | +0.4814 [0.4809, 0.4818] |
| 路径 A ALPHARMSD drmsd | 0.4858 | +0.3035 [0.3033, 0.3037] |
| 原生 / 路径 A coordination 900 对 | 0.1922 / 0.4060 | +0.0101 / +0.2238 [0.2237, 0.2240] |

读法（同一张卡内）：
1. 路径 A φ/ψ 0.237 ms = 平凡 TorchForce 下限 0.148 + 我们的图 0.089。按总时间算，路径 A φ/ψ 一步 0.419 ms 中，插件下限占 35 %，我们的图占 21 %。
2. RMSD 比平凡下限多 0.333 ms；比 φ/ψ 的图（0.089）仍大约 4 倍，是本卡上路径 A 里最大的单项。
3. 路径 B（两个 CV = 两个 TorchForce）+0.461 ≈ 2 × 路径 A φ/ψ 的 0.237（= 0.474），与"按 TorchForce 个数计固定成本"一致。
4. 原生实现比 TorchForce 低一个数量级（+0.01–0.02）。
与 10-28 5090 数字（RMSD +1.37 等）**不是同一张卡，不相减**；候选修改的 before/after 收益没有在这里测（需要改前源码的同机配对，设计 §5 R1/R2）。

## 没做

- 目标卡（4090/5090）上的 base / native / trivial / 路径 A / 路径 B / RMSD 同机重测与短 trace（S0 其余部分，5090 空闲后按计划表跑）。
- 候选修改的同机 before/after（RMSD Jacobi vs squaring、cvset_before vs 当前）。
- C 的处理（等用户定）。
- PATHMSD 多帧、SS optimal 的规模扫描（设计 §4.2：时间线指向它们时再做）。
