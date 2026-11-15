# MOLINK 腿 M3 R1：RMSD（ost_geom_bias 0.4.0，cv_kind 9）（2026-11-08，181 / 2080 Ti）

方案：`docs/design_molink_leg.md` §3.1。用户原话：2026-11-08 "rmsd  这个问题  Fused QCP / Jacobi 还是  GPU-Q-J 这是我查到的方法"；对"要我把这个方案写进 … 吗？只写方案，不写代码。"答"可以"；对"要我开始做 R1 吗？…"答"对的。。。 然后我们 MOLINK 还有多少没做 我看看"。

**状态：正确性完成（181），计时没做（R4 要 5090，要用户点头）。`build/molink/` 已换成 0.4.0**（用户 2026-11-08 对"要把 `build/molink/` 换成 0.4.0 吗？"答"好"；19:40 换，0.3.0 备份在 `build_molink_0.3.0_backup/`；换后默认路径 `tests/molink` 47 passed，`tests_molink_all_181_build_molink.log`）。

## 改了什么

| 文件 | 说明 |
|---|---|
| `src/om_sampling/backends/molink/ost_geom_bias.cu` | 0.4.0：cv_kind 9 = PLUMED RMSD；`jacobi4`（4×4 cyclic Jacobi，double，单线程，最多 10 轮，非对角全 0 即停，第 4 轮起按 NR 规则把可忽略元素置 0）、`rotation_q`、`msdKernel`（每个 RMSD CV 一个 block、256 线程：块内 scan 做链式接整体、固定树归约求中心 / rr01 / MSD、线程 0 做 Jacobi 和 w′ ≠ w 的转动项、逐原子写梯度槽）；`parse_pairs` 读 `msd_*` 键（权重归一、参考按对齐权重居中在 create 时做）；值走现有 partials → `pairReduceKernel`，力走 `pairForceKernel`；`describe` 加 `n_rmsd` |
| `src/om_sampling/runtime/molink_force.py` | `MSD_KINDS = ("rmsd",)`、`_msd_entries`；pathmsd 仍按名字拒绝 |
| `tests/molink/test_molink_rmsd.py`（新） | 13 个测试，见下 |
| 本目录 | `build.sh`（编到 `build_<tag>/`，`build/molink/` 不动）、`run_tests_181.sh`、`ost_geom_bias.cu.before`、`molink_force.py.before`、日志 |

ptxas（sm_75）：msdKernel 每线程栈 256 B、128 寄存器、26.8 KB shared（geomBiasKernel 176 B）——不会重现 0.3.0 之前每 Context 1.2 GB 的问题。

## 结果（`tests_rmsd_181_v1.log`：13 passed，62 s）

| 检查 | 结果 |
|---|---|
| DHFR 对拍（ropt 475 个重原子 > 256，跨多个 scan 块；rneq：只用 CA 对齐、位移用 N/CA/C，w′ ≠ w，squared；rsim simple；加一个共用原子的 coordination） | MOLINK mixed / double vs TorchForce double：E 2.9e-6（界 1.2e-5），F 1.3e-5（界 3.9e-5）；界 = 3 × TorchForce 自己 mixed vs double（E 3.9e-6，F 1.3e-5）+ 1e3 eps；读数 vs numpy 1.5e-14 |
| 确定性 | 同一坐标 5/5 次逐位相同（中间夹别的坐标） |
| 链式接整体（自由粒子、三斜盒，团簇被包回到不同晶胞面，8/8 帧确实被拆开） | E 1.3e-7（界 3.7e-7），F 9.1e-7（界 2.8e-6）；读数 vs numpy 2.8e-16 |
| Jacobi 边界情形（非周期、CUDA double；模块值由 E = s² 反推，对照 numpy SVD Kabsch 在 float32 舍入后的坐标上——模块按 ABI 拿到的就是 float32） | generic 1.4e-17、generic w′≠w 0、绕 x 转 180°（q ≈ (0,1,0,0)）7e-19、180° w′≠w 1.5e-18、完全相同 1.2e-24、共线（简并）6.7e-18、共面 1.5e-18；界 2.2e-13（1e3 eps × (1 + s)） |
| 报错路径（8 条） | 每条按原因字符串核对：msd_whole 无 PBC、原子数不符、原子越界、标志非 0/1、msd_ref 长度、kind 9 缺 msd 条目、msd_* 长度不一、cv_kind 10 |
| SegmentRunner 续跑（rmsd umbrella + schedule，周期盒，链式） | 600 步一次跑完 vs 300 + 新 Context 续到 600：位置、速度、colvar 逐位相同 |
| pathmsd | 仍按名字拒绝（R2） |

## 回归

整个 `tests/molink` 在 `build_v1` 上：**47 passed，0 failed，191 s**（`tests_molink_all_181_v1.log`；= 原有 34 + 新增 13），0.3.0 的配置在 0.4.0 上照常通过。

## R4 计时：RTX 5090（fulda，2026-11-08 21:35–21:42；用户："性能检查看看？" → 计划表 → "跑起来"）

脚本 `compare_rmsd.py`（复制 11-07 的 `compare_ss.py`，方法相同：DHFR 23,558 原子、mixed、所有 Context 并排、每轮随机顺序、
10 轮 × 2000 步、和同轮 base 配对相减、bootstrap 95 %）；`run_compare.sh`，模块 `build_v1/`（= 现在的 `build/molink/`）。
输出 `run_fulda/`（`t<T>.out`、`compare_t<T>.json`、`env.txt`）。开跑前 fulda load 0.00、GPU 0 %；跑完进程已退出。
181 冒烟（2080 Ti，2 轮 × 500 步，只用来跑通脚本）在 `smoke_181/`。

同一组坐标（crd）上三条腿的 bias 能量：159 CA 最大差 6.0e-8 kJ/mol，1268 重原子 2.3e-8 kJ/mol。

每步额外开销（ms/步，base 0.141 ms/步）：

| CV（OPTIMAL RMSD，harmonic） | MOLINK | TorchForce 路径 A（graphs 开） | PLUMED 1 线程 | 4 线程 | 8 线程 | 16 线程 |
|---|---|---|---|---|---|---|
| 159 CA | **+0.0396** [0.0395, 0.0400] | +0.4736 | +0.1688 | +0.1636 | +0.1633 | +0.1493 |
| 1268 蛋白重原子 | **+0.0771** [0.0769, 0.0772] | +0.9543 | +0.1674 | +0.1753 | +0.1769 | +0.1762 |

（MOLINK、TorchForce 四次运行之间相差 ≤ 0.0004；表里写的是 1 线程那次的区间，其余见 `t*.out`。）

- 159 CA：MOLINK 比 PLUMED 快 3.8–4.3 倍，比 TorchForce 快 12 倍。TorchForce +0.4736 与 11-07 同一用例（+0.472）一致。
- 1268 重原子：MOLINK 比 PLUMED 快 2.2–2.3 倍，比 TorchForce 快 12 倍。
- PLUMED 的开销几乎不随原子数变（0.15–0.18），和它每步的固定开销同量级（11-07：PLUMED 底价 +0.14–0.17）。
- MOLINK 从 159 到 1268 原子多了 0.037 ms；159 CA 时的 0.040 ms 比 coordination 1e5 对（+0.019，11-07）还高。哪一段占时间没拆
  （候选：单线程 double Jacobi、块内多遍同步、一个 block 处理全部原子），见"未确认"。

## M3+ gyrate（模块 0.4.1，2026-11-08 晚；用户："gyrate 做"、"顺序接着做 gyrate  但是看看算法 还是直接开干？"）

没有算法可选（contract §1.3 定死：PLUMED GYRATION TYPE=RADIUS），所以直接做。Rg² 就是"参考全为 0、SIMPLE、对齐 = 位移 = 权重
（1 或质量）"的 MSD，所以 gyrate 编码成 kind 9 的一个 MSD 条目，不新开 kernel；唯一的新东西是 PBC 规则：项目的组约定是
**相对第一个原子做最小镜像**（x₀ + mic(xᵢ − x₀)，TorchForce 腿 / numpy 参考如此，`docs/cv_gyrate_position_secondary.md` 写的 PLUMED
是链式；两者在组跨度 < 半个盒长时相同），新增 `msd_whole = 2`。模块升 0.4.1（`build/molink/` 里那份 0.4.0 没有这个模式）。

| 文件 | 说明 |
|---|---|
| `ost_geom_bias.cu` | `msd_whole` 0 / 1 / 2，2 = 相对第一个原子；校验信息；版本 0.4.1（改前 `ost_geom_bias.cu.0.4.0`） |
| `runtime/molink_force.py` | `GYRATE_KINDS`、`_gyrate_entries`（center mass 用 System 的质量）；`_cv_entries` / `geom_bias_config` 多传 masses（改前 `molink_force.py.0.4.0`） |
| `tests/molink/test_molink_gyrate.py`（新） | DHFR 对拍（80 CA 几何中心、400+ 重原子质量加权、和 rmsd 同一模块）+ 确定性；不同质量的自由粒子团簇跨晶胞面；`msd_whole` 越界报错 |
| `tests/molink/test_molink_geom.py` | `test_refusals` 原来拿 gyrate 当"没有模块"的例子，改成 hydration |
| `tests/molink/test_molink_rmsd.py` | 一条报错信息的匹配串跟着改 |

结果（181，`build_v2/`；`tests_molink_all_181_v2.log`）：

| 检查 | 结果 |
|---|---|
| DHFR | MOLINK mixed / double vs TorchForce double：E 1.1e-6（界 3.6e-5），F 3.1e-7（界 7.3e-6）；读数 vs numpy 8.9e-16；5/5 次逐位相同 |
| 团簇被拆到不同晶胞面（8/8 帧），不同质量 | E 6.2e-6（界 3.1e-5），F 3.6e-6（界 1.6e-5）；质量加权确实改变了值 |
| 整个 `tests/molink` | 49 passed、1 failed（就是上面那条过时的 `test_refusals`）；改后 `test_molink_geom.py` 重跑 6 passed |

**`build/molink/` 已换成 0.4.1**（用户 2026-11-08 对"要把它换成 0.4.1 吗？"答"跑"；22:04 换，0.4.0 备份在 `build_molink_0.4.0_backup/`）；换后默认路径整个 `tests/molink` **50 passed，0 failed**（`tests_molink_all_181_build_molink_041.log`）。gyrate 没做 5090 计时。

## 没做

- R2 pathmsd；R3 二级结构 optimal / simple。
- MOLINK RMSD 开销的拆分（nsys / 分段计时）。
- 和 `plumed driver` 的直接对拍：方案 §3.1 R1 写了"沿用 `tests/plumed_driver` 里已有的参考"，这次没做（**2026-11-14 补做，通过：`experiments/2026-11-14_molink_plumed_rmsd/RESULTS.md`**）；TorchForce 腿本身对 `plumed driver` 已验证（`experiments/2026-10-19_rmsd_path/RESULTS.md`：CV ≤ 1e-14），这里对的是 TorchForce 腿和独立的 numpy SVD。
- 原子很多（几千）时一个 block 是否够快：没测。

## 未确认（Claude 推断）

- Jacobi 早停（非对角全 0 即停 + NR 置零规则）和 TorchForce 腿固定 10 轮的差别只在舍入级：上面所有对拍都在噪声界内，但没单独比较两种停止规则。
- 单线程 double 的 Jacobi 在消费级卡（FP64 吞吐低）上的耗时没单独测；R4 只给出整体 +0.040 ms（159 CA），里面 Jacobi 占多少不知道。
