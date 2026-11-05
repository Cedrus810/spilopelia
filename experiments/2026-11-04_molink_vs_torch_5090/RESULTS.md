# TorchForce vs MOLINKForce 同一次运行、同一张卡（RTX 5090，fulda；2026-11-04）

用户："molink 版本 和 torch 版本 快多少 可以饰演了"。用途：用 openmm-ES 自己写的脚本（`compare.py`，没有用 molink 的），核实 molink 报告的数
（`molink/experiments/2026-11-04_fulda_5090/RESULTS.md`：φ/ψ umbrella 每步额外开销，TorchForce +0.246 ms vs MOLINKForce +0.0034 ms）。

## 条件

- fulda（RTX 5090，驱动 615.71.09），20:12 启动时 load 0.08、GPU 0 %。运行目录 `runs/20261104T201221/`（`env.txt`、`compare.log`、`summary.json`），`exit=0`，结束后 fulda 上没有残留进程。
- DHFR（openmmtools JAC，23,558 原子，PME 0.9 nm，HBonds），CUDA mixed，LangevinMiddle 300 K / 1 ps⁻¹ / 2 fs。
- 测法同 `experiments/2026-10-28_perf_ledger/ledger_protein.py`：5 个 Context 在同一个进程里，10 轮打乱顺序 × 2000 步，预热 500 步，每轮与 base 配对，bootstrap 95 % 区间。
- 在 base 上 minimize 一次，所有 Context 用同一组坐标出发（不在 MOLINK 的 Context 上 minimize）。
- MOLINKForce：molink 构建 `ldr-20261104T163859`（sm_75 + PTX，在 5090 上 JIT），φ/ψ 模块 0.2.0（`experiments/2026-11-03_molink_abi_align/`）。TorchForce：`PathABias`，CUDA Graphs 开。
- φ/ψ 是中间那个蛋白残基（79）；κ [200, 150] kJ/mol/rad²，中心 [−1.2, 2.9] rad。

## 先核对是同一个 bias

起始坐标上 bias 的能量（force group 1）：TorchForce 588.896057，MOLINK 588.895860 kJ/mol，差 1.97e-4。
与 11-02 基准里 TorchForce 自己 mixed vs double 的差（2.3e-3 kJ/mol）同量级以下，是 float32 坐标的舍入。

## 每步时间（ms/step，中位数；额外开销 = 与 base 配对的差，括号是 95 % 区间）

| 配置 | ms/step | 比 base 多 | ns/day（2 fs） |
|---|---|---|---|
| base | 0.1416 | — | 1220 |
| 原生 CustomCVForce φ/ψ | 0.1574 | +0.0159 [+0.0157, +0.0160] | 1098 |
| 空 TorchForce（插件底价，Graphs 开） | 0.3032 | +0.1617 [+0.1615, +0.1618] | 570 |
| **TorchForce 路径 A φ/ψ（Graphs 开）** | 0.3873 | **+0.2457** [+0.2456, +0.2458] | 446 |
| **MOLINKForce φ/ψ（0.2.0 模块）** | 0.1454 | **+0.0038** [+0.0035, +0.0039] | 1188 |

- **额外开销**：TorchForce / MOLINK = 0.2457 / 0.0038 ≈ 65 倍（按区间端点算 63–70 倍）。
- **整步**：0.387 → 0.145 ms，快约 2.7 倍。MOLINK 比原生 CustomCVForce 还少 0.012 ms/步。
- **和 molink 报告的对比**：TorchForce +0.2457 vs 他们 +0.2460；空 TorchForce +0.1617 vs +0.1611；原生 +0.0159 vs +0.0167；MOLINK +0.0038 vs +0.0034。都在约 0.001 ms 以内，**molink 的数得到复现**。和我们 10-28 的 5090 账本（空 TorchForce +0.161、路径 A +0.246）也一致。

## 局限

- 只跑了一次、一个体系（DHFR）、mixed；没跑 nsys。
- MOLINK 用的是 sm_75 + PTX 在 5090 上 JIT 的构建，没有为 sm_120 原生编译。
- 只比了路径 A 的 φ/ψ umbrella。路径 B（MetaD / OPES / eABF 的表）MOLINK 那边还没有模块。

## 加上 openmm-plumed（用户 2026-11-04："然后可以加 openmm-plumed 的水平吧"）

`compare.py --plumed`：多一个 `plumed_pp`，即 PlumedForce + TORSION + RESTRAINT（同一个 φ/ψ umbrella，脚本由 `diagnostics.plumed_driver.plumed_input` 生成）。
用 `experiments/2026-10-30_openmm_plumed` 的可移植构建（`build_portable/`、`plumed_portable/`），这是它第一次在 fulda 上运行，加载正常。
`run_fulda_plumed.sh`：PLUMED 线程 1 和 8 各跑一整组（6 个配置在同一进程里，10 轮 × 2000 步）。运行目录 `runs/20261104T201811_plumed_t1/`、
`runs/20261104T201926_plumed_t8/`。20:18 启动时 fulda load 0.05、GPU 0 %，结束后没有残留进程。

**先核对是同一个 bias**（起始坐标，force group 1）：
- t1：TorchForce 589.907593，MOLINK 589.907485，PLUMED 589.906826 kJ/mol，最大差 7.7e-4；
- t8：最大差 5.2e-4。

都是 float32 坐标的舍入量级。两组的起始能量和第一次（588.896）不同，是因为每次都在 CUDA 上重新 minimize，minimize 的结果不可复现（§14 已记）；同一组里各配置用的是同一组坐标。

| 配置（比 base 多，ms/step，95 % 区间） | PLUMED 1 线程那组 | PLUMED 8 线程那组 |
|---|---|---|
| 原生 CustomCVForce | +0.0168 | +0.0168 |
| 空 TorchForce | +0.1610 | +0.1611 |
| **TorchForce 路径 A φ/ψ** | **+0.2460** [0.2456, 0.2462] | **+0.2459** |
| **PlumedForce φ/ψ** | **+0.1702** [0.1688, 0.1760] | **+0.1532** [0.1502, 0.1545] |
| **MOLINKForce φ/ψ** | **+0.0036** [0.0035, 0.0037] | **+0.0033** |

整步（base 0.1416 ms/step，1220 ns/day）：TorchForce 0.388 ms（446 ns/day）；PLUMED 1 线程 0.312 ms（554），8 线程 0.295 ms（586）；原生 0.159 ms（1089）；MOLINK 0.145 ms（1189）。

**读法**：
- 这个最简单的 CV 在 5090 上：**PLUMED 比 TorchForce 路径 A 快**（+0.15–0.17 vs +0.246 ms）。TorchForce 光插件底价就有 +0.161 ms，和 PLUMED 每步一次 CPU 往返的代价差不多。
- **MOLINK 比 PLUMED 快约 45–50 倍**（额外开销 0.0033–0.0036 vs 0.153–0.170 ms），整步快约 2 倍，也比原生 CustomCVForce 快。
- PLUMED 从 1 线程加到 8 线程只省 0.017 ms：φ/ψ 计算量很小，PLUMED 的开销主要是每步搬坐标、搬力和同步，不是 CV 计算本身（推断，没跑 nsys 拆分）。
- 只有 φ/ψ。10-30 / 10-31 的对照里，CV 计算量大时（coordination 1e5 对、ALPHARMSD）排序会变，那些 CV 这次没测，MOLINK 那边也还没有对应模块。

## 路径 B（MetaD 的二维表）：冒烟（181，2026-11-05；用户："顺便 问一嘴我们metad 速度大改多快？"；fulda 当时有别人在跑，用户说半夜空出来）

`compare.py --pathb`：在同一进程里多三组配置，都是 φ/ψ 上 101×101 的周期表（10-28 账本的 MetaD 网格）：原生 CustomCVForce、TorchForce 路径 B（`PathBMetaD`）、MOLINK 路径 B（`PathBMolink`，M2）。另外计时换表：`set_values` + 一次 `getState`，各 20 次。
冒烟：181（2080 Ti；GPU 同时在跑回归），2 轮 × 500 步，`smoke_pathb_181/`。**只证明脚本能跑通，下面的时间不能作性能结论。**

- 三种路径 B 在起始坐标上的表格能量：都是 2.836920 kJ/mol，最大差 2.0e-7。
- 每步额外开销（参考）：TorchForce 路径 B +0.896，MOLINK 路径 B +0.028，原生 +0.041 ms；路径 A：TorchForce +0.465，MOLINK +0.013 ms。
- **换表（参考）：MOLINK 21.8 ms，TorchForce 5.7 ms**（都含一次 getState：分别是 0.40、1.25 ms）。MOLINK 换表更慢。推测时间花在宿主上：算 16 万个样条系数（`spline_coefficients`），再把 Python 列表经 SWIG 交给 `setTableValues`。没拆开测。MetaD 每个 PACE 换一次表，strict 模式下换表在关键路径上，要和每步开销一起看。
- **更正（2026-11-05 晚）**：换表慢的原因是 Python 列表 + SWIG 逐个转换（约 15 ms），已修，181 上 21.8 → 5.8 ms，见 `../2026-11-05_molink_table_commit/RESULTS.md`。
- 正式测量：`run_fulda_pathb.sh`（fulda，10 轮 × 2000 步），等用户说 fulda 空了再跑。

## 路径 B 正式测量（fulda，RTX 5090，2026-11-06 01:41–01:44；用户："fulda 上跑完了。。。 你有什么要测试的跑一波"）

`run_fulda_pathb.sh` → `runs/20261106T014141_pathb/`；开始时 load 0.08、GPU 0 %。用的是 11-05 晚修过的代码（ndarray 传表、`ost_spline2d_mt`）。
同一组坐标上的表格能量：原生 2.852532、TorchForce 2.852533、MOLINK 2.852533 kJ/mol（最大差 1.9e-6）；路径 A 能量差 5.3e-5。

| 配置（比 base 多，ms/步，95 % 区间；base 0.1416） | |
|---|---|
| 原生 CustomCVForce 路径 A | +0.0161 [0.0160, 0.0163] |
| 空 TorchForce | +0.1611 |
| TorchForce 路径 A φ/ψ | +0.2459 [0.2458, 0.2460] |
| MOLINK 路径 A φ/ψ | +0.0035 [0.0034, 0.0037] |
| 原生 路径 B（2D 表） | +0.0163 [0.0162, 0.0165] |
| **TorchForce 路径 B（2D 表）** | **+0.4826** [0.4824, 0.4828] |
| **MOLINK 路径 B（2D 表）** | **+0.0074** [0.0073, 0.0075] |

- 路径 B 每步额外开销 TorchForce / MOLINK = 65 倍；MOLINK 比原生 CustomCVForce 还少一半。路径 A 的数和 11-04 一致（复现）。
- **换表（set_values + 一次 getState）：MOLINK 1.30 ms，TorchForce 2.17 ms**（getState 单独 0.19 / 0.66 ms）；181 上分别是 3.8 / 5.8（宿主 CPU 慢）。
- 端到端 MetaD（含 Sidecar）见 `../2026-11-05_metad_profile/RESULTS.md` 末节。
