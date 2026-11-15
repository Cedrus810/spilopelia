# hydration 接 molink 邻居表（ost_geom_bias 0.7.0）（2026-11-11；molink 设计稿第 4 步）

用户原话：2026-11-10 对"要我开始把 hydration 接到 molink 的 `neighbor_pairs` 上吗？"答"搞起来"；回归改到 fulda：
对"要我把完整回归和 5090 计时都放到 fulda 上跑吗？"答"对对对 走起 fulda空的"。
molink 侧：`/home/ruigengji/molink/docs/NEIGHBOR_LIST_DESIGN.md`（第 1–3 步已完成，对方报告）、`HANDOFF_2026-11-10.md`；构建 `np-20261110T155946`。

## 做法：邻居表模式和全部对逐位相同

- molink 的对表是 OpenMM 邻居表（cutoff 0.9 nm + padding）按组筛出来的超集。不在表里的对距离超过 cutoff ≥ r_off，在全部对的版本里它的 q 就精确等于 1。
- `hydMaskKernel`：每对一个线程，在"溶剂原子 × 溶质原子"的位图上 `atomicOr` 置位（OR 与顺序无关，结果确定）。
- `hydKernel`：位图里置了位的对才算 q，其余 q = 1、dq = 0（和全部对版本里这些对的值一样）；位图为空的溶剂原子直接跳过（全部对版本里它贡献 1 − 1 = 0、梯度 0）。
  乘法、前缀积、求和的顺序都不变，所以结果逐位相同：不需要定点原子加，也不需要 molink 排序。
- 接口：每个用表的 hydration CV 对应一张名为 `hyd<CV 编号>` 的表（A = 溶剂，B = 溶质，d_max = r_off）；配置 `hyd_list`（0 / 1）；
  Python `PathAMolink(..., hydration_neighbor_list=True)`、`PathBMolink(..., hydration_neighbor_list=True)`，默认关。
  需要 System 里有带 cutoff 的 NonbondedForce（molink 的要求），list 模式下同一 CV 的溶剂 / 溶质原子不能重复。

## 改了什么

| 文件 | 说明 |
|---|---|
| `src/om_sampling/backends/molink/ost_geom_bias.cu` | 0.7.0：`hydMaskKernel`；`hydKernel` 读位图；顶层 `neighbor_lists` 解析；`hyd_list` 与校验（表名、组大小、d_max ≥ r_off、原子不重复）；`neighbor_pairs` / `neighbor_counts` 绑定；位图 scratch。改前 `ost_geom_bias.cu.0.6.1` |
| `src/om_sampling/runtime/molink_force.py` | `hydration_neighbor_list`、`_attach_lists`；改前 `molink_force.py.0.6.1` |
| `tests/molink/test_molink_hydration_nlist.py`（新） | 7 个测试，见下 |

ptxas（sm_75）：hydKernel 66 寄存器、栈 0；hydMaskKernel 19 寄存器、栈 0。

## 正确性（181，`tests_nlist_181_v1b.log`：7 passed）

| 检查 | 结果 |
|---|---|
| DHFR（PME 0.9 nm）：L = 25 / 70 两个 hydration CV + coordination，全部对 vs 邻居表，mixed / double，12 帧（含 4 帧移动 0.1 nm） | **24/24 次求值能量、力逐位相同** |
| 沿邻居表 Context 的 1000 步 Langevin（途中重建、重排），每 100 步把坐标交给全部对 Context，比 bias 组 | **10/10 逐位相同** |
| 路径 B：1D metad 表在 hydration 上，PathBMolink 全部对 vs 邻居表 | 10/10 逐位相同 |
| 报错（没声明表、组不对、d_max < r_off） | 按原因字符串核对 |
| SegmentRunner 续跑（邻居表模式） | 逐位相同 |

第一次跑（`tests_nlist_181_v1.log`）有一个失败：原来的测试要求"全部对 / 邻居表两个 Context 同种子跑 1000 步，轨迹逐位相同"，第 100 步就不同。
诊断（`diag_dynamics.py` / `.log`）：同一组坐标上，**第 1 组（我们的 bias）两边逐位相同；第 0 组（OpenMM 自己的力）差 1.75e-4 kJ/mol/nm**，
`setVelocitiesToTemperature` 后速度也差 2.7e-8。也就是用了 molink 的邻居表后，OpenMM 自己的力在 mixed 精度的舍入级上变了，测试前提不成立；
改成上表第二行的做法。

**原因（2026-11-11 对照，molink-56 提议；`diag_dynamics2.py` / `.log`，181）：与邻居表无关，是 OpenMM CUDA 默认不保证两个 Context 之间逐位可重复。**

| 对照（DHFR mixed，同一组坐标） | 第 0 组 max\|dF\| | 第 1 组 | 设温度后 max\|dv\| | 10 步后 max\|dx\| |
|---|---|---|---|---|
| A：全部对 vs 全部对，默认属性 | 1.75e-4 | 0 | 2.6e-8 | 9.6e-8 |
| A0：全部对 vs 邻居表，默认属性 | 1.68e-4 | 0 | 2.8e-8 | 3.1e-7 |
| B：全部对 vs 邻居表，两边 `DeterministicForces=true` | **0** | 0 | **0** | **0** |
| C：全部对 vs 全部对，两边 `DeterministicForces=true` | 0 | 0 | 0 | 0 |

Claude 之前的推断（"molink 的空 interaction 改变了 OpenMM 的力"）是错的，已更正。据此加了 `test_dynamics_bitwise_deterministic`：两边都设
`DeterministicForces`，全部对 vs 邻居表同种子 1000 步，整条轨迹逐位相同。

## 回归

181 上整个 `tests/molink` 没跑成（`tests_molink_all_181_v1.log`：52 个都是 `No compatible CUDA device is available`）：
181 的 GPU 当时被别的项目占着（PID 3397115，`/home/ruigengji/E3A` 的 `scripts/featurize.py`，8.3 / 11 GB，Default 计算模式；不是本窗口启动的，没动）。
改在 fulda 上跑：**整个 `tests/molink` 84 passed，0 failed**（0.7.0 + molink `np-20261110T155946`，`run_fulda/tests_molink_all_fulda_v1.log`，
1231 s，15:53–16:15，在计时之后顺序跑，没有重叠）。

## 5090（fulda，2026-11-11 15:46–15:53；`run_fulda_all.sh`，PID 498343）

先冒烟（`run_fulda/smoke/`，2 轮 × 200 步，exit 0），再正式计时（`run_fulda/compare/`，`compare_nl.py`，DHFR mixed，10 轮 × 2000 步，所有 Context 并排、
每轮随机顺序、和同轮 base 配对相减、bootstrap 95 %；开始时 fulda load 0.00、GPU 0 %）。base 0.1416 ms/步。

三档 L 在 crd 的 bias 能量：all / list / decl **逐位相同**（5090 上也成立）。

每步额外开销（ms/步）：

| L | 全部对 `all` | **邻居表 `list`** | 声明表但模块算全部对 `decl` | 转换 `decl − all` |
|---|---|---|---|---|
| 25 | +0.0264 [0.0263, 0.0265] | **+0.0317** [0.0315, 0.0318] | +0.0424 | 0.016 |
| 64 | +0.0423 [0.0422, 0.0424] | **+0.0362** [0.0359, 0.0366] | +0.0588 | 0.017 |
| 256 | +0.1419 [0.1413, 0.1426] | **+0.0581** [0.0578, 0.0584] | +0.1591 | 0.017 |

- molink 每步的转换约 0.016–0.017 ms、不随 L 变（与 molink 自己报的 5090 0.015 ms 一致）。
- L = 25：邻居表比全部对慢 0.005 ms（全部对 0.6.1 已经很快，省下的不够抵转换）；L = 64：快 0.006；L = 256：快 2.4 倍。交叉点在 25–64 之间，没细扫。
- 全部对这一列与 11-10 的 0.6.1 配对计时（+0.025 / +0.041 / +0.138，旧 molink 构建）一致。
- `list` 模式默认关（`hydration_neighbor_list=False`），没有加自动选择。

## 未确认（Claude 推断）

- 181 那次"No compatible CUDA device"推断是显存不够建 Context：没逐个核实。

## `build/molink/` 换成 0.7.0（用户 2026-11-11 "好的"，回答"要把 `build/molink/` 换成 0.7.0 吗？"）

16:42 换，0.5.0 备份在 `build_molink_0.5.0_backup/`，`cmp` 与 `build_v1/` 相同。换后默认路径（旧 molink 构建 `ldr-20261104T163859`）整个 `tests/molink`：
**77 passed，8 skipped，0 failed**（`tests_molink_all_181_build_molink_070.log`，6 分钟）；8 个 skipped 是邻居表测试（旧构建没有 `addNeighborList`）。
