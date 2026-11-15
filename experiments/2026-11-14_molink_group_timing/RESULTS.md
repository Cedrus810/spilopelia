# 组点 / gyrate 的 5090 计时（E1 覆盖缺口，2026-11-14）

STATUS 工作顺序第 4 项"group/gyrate timings"；`docs/design_molink_leg.md`"未完成的测量与边界"里"组点大规模及 gyrate 的目标卡性能：尚未系统测量"；
`experiments/2026-11-10_molink_a2_groups/RESULTS.md`"5090 计时没做"；`experiments/2026-11-08_molink_rmsd/RESULTS.md`"gyrate 没做 5090 计时"。
用户 2026-11-14："5090 现在正好空的 你就进去用。。。 可以继续往下做"。

## 做法

`compare_grp.py`（`experiments/2026-11-14_local_q/compare_lq.py` 的拷贝，方法相同：DHFR 23,558 原子、mixed，所有 Context 并排、每轮打乱顺序，10 轮 × 2000 步，和同轮 base 配对相减，bootstrap 95 %）/
`run_timing.sh`（PID 984308，`pids_fulda.txt`），fulda 2026-11-14 19:45–19:47，开跑前 load 0.01、GPU 0 %、2 MiB，exit 0。
腿：TorchForce 路径 A（graphs 开）、MOLINK（`build/molink/` = 0.8.5，molink np 构建）、openmm-plumed（`build_portable` + `plumed_portable`，16 线程）。

| 用例 | CV |
|---|---|
| gyrca | gyrate，159 个 CA，几何中心（PLUMED `GYRATION_FAST`） |
| gyrh | gyrate，1268 个蛋白重原子，质量加权（`GYRATION_FAST MASS_WEIGHTED`） |
| dcom | 残基 10–19 与 60–69 的重原子（76 / 71 个）质心距离（`COM` + `DISTANCE`） |
| dcomb | 前 600 个与后 600 个蛋白重原子的质心距离 |

## 结果（每步额外开销，ms/步；base 0.1419）

| 用例 | MOLINK | TorchForce | PLUMED-16 | PLUMED / MOLINK |
|---|---|---|---|---|
| gyrca | **+0.0085** [0.0083, 0.0087] | +0.258 | +0.144 | 17× |
| gyrh | **+0.0308** [0.0306, 0.0311] | +0.270 | +0.171 | 5.6× |
| dcom | **+0.0038** [0.0036, 0.0040] | +0.259 | +0.147 | 39× |
| dcomb | **+0.0086** [0.0084, 0.0089] | +0.267 | +0.185 | 21× |

TorchForce 的 +0.26 ms 基本与 CV 大小无关（固定的插件开销，同 11-04 φ/ψ 的 +0.25）；PLUMED 的 +0.14–0.19 也以每步 GPU↔CPU 往返为主。

**crd 上的 bias 能量（定义是否一致）**：

| 用例 | TorchForce | MOLINK | PLUMED |
|---|---|---|---|
| gyrca | 0.259110928 | 0.259110188 | 0.259110214 |
| gyrh | 0.000328571 | 0.000328494 | **0.0588300** |
| dcom | 28.1081581 | 28.1080458 | 28.1080467 |
| dcomb | 13.6753845 | 13.6754279 | **7.2141847** |

gyrca、dcom 三条腿一致（差在 mixed 精度量级）；**gyrh、dcomb 的 PLUMED 值和我们两条腿不同**（TorchForce 与 MOLINK 彼此一致）。
已记录的候选：组的 PBC 约定不同（我们相对第一个原子最小镜像，PLUMED 按给定顺序链成整体，组跨度 < 半个盒长时两者相同；`docs/cv_gyrate_position_secondary.md`、`experiments/2026-11-08_molink_rmsd/RESULTS.md`），两个不一致的用例都是跨整个蛋白的大组。
但 gyrca 也跨整个蛋白却一致，所以这个解释不完整；**原因没查**。这两个用例的计时只说明开销，不说明 PLUMED 算的是同一个量。

**2026-11-15 查清（`diag_pbc.py` / `diag_pbc.log`，181 CPU，numpy）**：在 crd 结构上用三种组展开规则重算——(a) 我们的（相对组内第一个原子最小镜像，contract §1）、(b) PLUMED 的（按给定顺序链接相邻原子）、(c) 不做 PBC：

| | (a) 我们 | (b) PLUMED 链式 | (c) 原始坐标 | 三条腿记录的 E |
|---|---|---|---|---|
| gyrca | Rg 1.528012（E 0.25911） | 1.528012 | 1.528012 | 都是 0.25911 |
| gyrh | Rg 1.597437（E 0.000328493） | Rg 1.565698（E 0.05883） | 1.565698 | TorchForce / MOLINK 0.000328571 / 0.000328494，PLUMED 0.0588300 |
| dcomb | d 1.522980（E 13.6754） | d 1.379847（E 7.21418） | 1.379847 | 13.6753845 / 13.6754279，PLUMED 7.2141847 |

PLUMED = 链式 = 原始坐标（crd 里蛋白本来是完整的），我们两条腿 = 规则 (a)，到记录的全部位数。蛋白重原子的跨度 4.70 nm 超过半个盒长 3.08 nm：规则 (a) 把离第一个原子超过 L/2 的原子换到别的镜像，把完整的分子拆开，**所以这两例里 TorchForce 和 MOLINK 算的是错误的物理量，PLUMED 是对的**。gyrca 三种规则相同：所有 CA 都在离第一个 CA 的 L/2 以内。
（中途 Claude 一度说 PLUMED 输入缺 `MASS_WEIGHTED`，是 `cut -c1-200` 截断了长行看错了，输入里有。）
这是 contract §1 组点 PBC 约定本身的限制（写着"组跨度小于半个盒长时两者一致"，但超过时不报错、静默给错值），影响所有用组的 CV（gyrate、组点 distance / angle / torsion / position）以及两条腿；怎么改要用户定（见 STATUS）。

## 修正：组改用 PLUMED 的链式（用户 2026-11-15 "A"）

Claude 给的三个选项：(A) 改成链式（X_i = X_{i-1} + mic(x_i − x_{i-1})，= PLUMED）；(B) 保留并在跨度超过半盒时报错；(C) 同一 OpenMM 分子内不展开。用户选 "A"。

| 部分 | 改动 |
|---|---|
| contract §1、`spec/cv.py` 文档、`docs/cv_gyrate_position_secondary.md` | 组的 PBC 规则改为链式；写明前提（按给定顺序相邻原子 < 半个盒长）和旧规则的问题 |
| numpy 参考 `cv/reference.py` | `point()`、gyrate 改用已有的 `make_whole`（PLUMED makeWhole） |
| TorchForce 腿 `backends/torch/cvset.py` | 每个组内原子的参考原子 = 前一个原子；mic 后的相邻差值做分段前缀和（float64 cumsum，`e_first`） |
| MOLINK `ost_geom_bias.cu` 0.8.6（`build_v9`） | groupKernel：whole 组用块内 Hillis–Steele 扫描链接（同 msdKernel 的 msd_whole 1）；`runtime/molink_force.py` 给 gyrate 发 `msd_whole 1`（原来 2）。模块仍接受 2，但不再发 |
| 测试 | `tests/torch_backend/test_cvset.py::test_group_wider_than_half_box`（新）、`test_group_extent_precondition` 改为检查相邻原子步长；`tests/molink/test_molink_gyrate.py::test_group_wider_than_half_box`（新） |

**验证（fulda，`env_v9.txt`）**：

| 检查 | 结果 |
|---|---|
| crd 上三条腿的 bias 能量（`timing_v9/compare_t16.log`，重跑 `compare_grp.py`，PLUMED = openmm-plumed portable） | gyrh：TorchForce 0.058831349 / MOLINK 0.0588299817 / PLUMED 0.0588299759；dcomb：7.21412134 / 7.21418488 / 7.21418474；gyrca、dcom 不变且一致。**和 PLUMED 一致了** |
| 新测试（CPU）：一条跨度 5.17 nm 的链（半盒 1.00 nm），逐原子按格矢包裹 | Rg / Rg(质量) / 质心距离 = 未包裹分子的值（距离按 §1 在两个点之间取最小镜像）；旧规则的 Rg 0.9987 ≠ 1.5883（`tests_wide_v9.log`：test_cvset 4 passed） |
| 新测试（MOLINK）：跨度 6.66 nm 的链（半盒 1.50 nm），6 帧 | TorchForce mixed / double、MOLINK 在界内，读数 vs numpy 4.7e-15；旧规则 Rg 1.35 ≠ 2.04（`tests_wide_molink_v9.log`：test_molink_gyrate 4 passed） |
| 整套回归 | `tests/torch_backend` 77 passed + 新测试第一版 1 failed；`tests/molink`（build_v9）148 passed + 新测试第一版 1 failed（`tests_torch_backend_v9.log`、`tests_molink_all_v9.log`）。两个失败都是测试的期望值写错（拿未取最小镜像的原始质心距离 3.68 当期望，而 §1 的距离在两个点之间取最小镜像 = 1.43）；改后这两个文件单独重跑通过，**改后没有再完整跑整套** |

没做：`tests/plumed_driver` 里组点 / gyrate 的 PLUMED 对拍（要 181 的 GPU）；小组上新旧规则结果相同，那些对拍不受影响（未重跑）。

## 补充：多组点 angle / torsion 与 COMBINE（2026-11-15 16:06–16:08，用户"还有哪里 没做完"；`run_timing_more.sh` → `timing_more/`）

同样方法，`build/molink/` = 0.8.6；开跑前 GPU 0 %。用例：ag = 三个残基组（10–19、60–69、100–109 的重原子）质心的 angle；tg = 四个（10–19、40–49、70–79、100–109）的 torsion；
comb = COMBINE（组点距离 10–19 / 60–69 + 0.5 × 上面的组点 angle）。crd 上 bias 能量三条腿一致（差 ≤ 4.6e-5，mixed 量级）。base 0.1411。

| 用例 | MOLINK | TorchForce | PLUMED-16 | PLUMED / MOLINK |
|---|---|---|---|---|
| ag | **+0.0081** [0.0080, 0.0083] | +0.372 | +0.152 | 19× |
| tg | **+0.0091** [0.0089, 0.0092] | +0.407 | +0.173 | 19× |
| comb | **+0.0149** [0.0148, 0.0151] | +0.452 | +0.174 | 12× |

## 文件

`compare_grp.py`、`run_timing.sh`、`timing/`（`compare_t16.json`、`compare_t16.log`、`t16.out`、`plumed_*.dat`）。

## 没做

- PATHMSD F ≥ 100、更大原子组。
