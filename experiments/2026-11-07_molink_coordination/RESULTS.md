# MOLINK 腿 M3 第一个重 CV：coordination / contacts（2026-11-07）

用户 2026-11-07："可以试试"（回答"要按这个思路开始做 MOLINK 的 coordination 模块吗？"，思路：先写成少量融合 kernel、表放在固定地址，
测完每步开销再看要不要 CUDA Graphs）。设计 `docs/design_molink_leg.md`（M3，K3 默认顺序 coordination 在先）；语义 contract §1.1。

## 做了什么

- `src/om_sampling/backends/molink/ost_geom_bias.cu` 0.2.0 → **0.3.0**（改动前的源文件：`ost_geom_bias.cu.before`）：
  - 新 CV 种类 `cv_kind 7` = 成对求和（coordination、contacts）：s = Σ_p w_p sw(r_p)，sw = 1/(1+(r²/r0²)^(nn/2))，可选 quintic taper，
    周期体系逐对最小镜像（和 TorchForce 腿 `backends/torch/cvset.py` 同一定义）。新配置键 `pair_*`、`pcv_*`（文件头有说明）；没有这些键的
    0.2.0 配置不受影响。
  - 每次力计算 4 个 kernel + 1 次清零，**不用 atomic**：逐对算值和梯度 → 每个成对 CV 一个 block、固定顺序归约 → 原主 kernel（读 s、写 dE/ds）
    → 逐原子按固定顺序汇总力。同一输入逐位可复现。
  - 成对数组和工作区在第一次 enqueue 时 `cudaMalloc` 一次，之后地址不变（以后若做 CUDA Graph 捕获需要这一点）。
  - **顺带修了一个 M1 起就有的问题**：原主 kernel 每线程 19,632 B 的栈（局部数组 x / f / g），CUDA 按"栈 × 满载线程数"给每个 Context
    预留 local memory。改成 `__shared__`（这个 kernel 只有一个线程，算术不变）后栈 176 B。见下"显存"。
- `src/om_sampling/runtime/molink_force.py`：`_pair_entries`，coordination / contacts 进模块（pair 列表 = `cv.pairs.pair_indices`，和 TorchForce
  腿相同）；路径 A、路径 B（metad / opes 表）、eABF 的组装器都经 `_cv_entries`，所以都能用。改动前：`molink_force.py.before`。
- `tests/molink/test_molink_pairs.py`（新，12 个）。
- 构建：`build_v1/`（第一版，栈 19.6 KB）、`build_v2/`（shared 修复后）、`build_v3/`（归约 / 力汇总改写，= 现在的源码）；
  `build/molink/` 2026-11-07 17:49 换成 0.3.0（见末节）。

## 正确性（181，2080 Ti）

`run_tests_181.sh`（`OM_ES_MOLINK_MODULES` 指向本目录的构建）。

| 检查 | 结果 | 日志 |
|---|---|---|
| 对拍（周期三斜 / 非周期，40 个自由粒子；两个 coordination（组有重叠；nn 8 + cutoff taper）、带负权重的 contacts、共用原子的 distance；harmonic + upper_wall），MOLINK mixed / double vs TorchForce double，界 = 3 × TorchForce 自身 mixed-vs-double + 1e3 ε | 周期：E 1.6e-4（界 4.1e-4）、F 7.3e-4（界 3.4e-3）；非周期：E 1.7e-4（界 1.6e-3）、F 7.2e-4（界 3.2e-3）；读数 vs numpy 3e-14 | `tests_pairs_181.log` |
| 确定性：同一坐标，中间插别的坐标，重复 20 次 | 20/20 逐位相同 | 同上 |
| 路径 B：二维 metad 表 on (coordination, distance)，PathBMolink vs PathBMetaD | E 1.8e-6（界 2.5e-5）、F 6.0e-6（界 5.3e-5） | 同上 |
| create 报错（自配对、重复对、nn 奇数、cutoff 反了、无 cutoff 却给 start、缺 pcv 项、原子越界） | 7 种都按原因报出 | 同上 |
| SegmentRunner 续跑（harmonic on coordination + distance，带 schedule） | 位置 / 速度 / colvar 逐位相同 | 同上 |
| 整个 `tests/molink`（原有 19 个 + 新 12 个） | build_v1：31 passed（135 s）；**build_v2：31 passed（112 s）** | `tests_molink_all_181_build_v1.log`、`tests_molink_all_181_build_v2.log` |

## 显存：每个 MOLINK Context 多占约 1.2 GB（M1 起就有），已修

`vram_per_context.py`：每个 Context 一个 PathAMolink（distance 上的 harmonic），算一次力，读本进程的 GPU 显存（nvidia-smi）；建 3 个 Context。

| 模块 | 每个 Context（MiB） |
|---|---|
| 只有 OpenMM（对照） | 158 |
| `build/molink`（0.2.0，现在生产用的） | **1396** |
| `build_v2`（0.3.0，shared 修复） | **160** |

1396 − 158 = 1238 MiB，和按栈算的 19,632 B × 68 SM × 1024 线程 = 1306 MiB 同量级（`vram_per_context_181.log`）。这是能区分对错的检查：
只改了栈的位置，多出来的显存就没了。5090（170 SM × 1536 线程）上按同样算法约 5 GB / Context —— **推算，没在 5090 上测**。
影响：一张卡上开多个 MOLINK Context（多 walker、对照脚本里多个 Context）时显存被吃光；181 上计时脚本的冒烟就是这样 OOM 的
（第 4 个 MOLINK Context，`smoke_181` 第一次，日志已被覆盖；报错 "CUDA: out of memory"）。

## 性能（fulda，RTX 5090，2026-11-07 17:01–17:15；用户："跑"）

`compare_coord.py`（`../2026-10-30_openmm_plumed/compare.py` 的方法：DHFR 23,558 原子，mixed，所有 Context 并排、每轮随机顺序、
10 轮 × 1000 步，相对 base 配对、bootstrap 95 % 区间）。coordination = 蛋白重原子前 n 个 × 后 n 个，r0 0.6、nn 6、无 cutoff，harmonic。
开始前 fulda load 0.00、GPU 空。冒烟：`smoke_181/`（181）。

- 第一次（17:01）在 4e5 对上 NaN：harmonic at = 10 时起始结构上 bias 能量约 1.9e7 kJ/mol（181 冒烟只跑 100 步没暴露），
  按 PID 停掉，4e5 对一档改为以 s(crd) = 6249.121 为中心（其余档和 10-30 相同，便于对照），`run_fulda_failed_nan_1703/`。
- **v2**（`build_v2`，单 block 归约、每原子一线程汇总力）：`run_fulda/`，PLUMED 1 / 8 / 16 线程。
- **v3**（`build_v3`，每 CV 补齐到 256 的倍数、逐对 kernel 里 block 内归约；每原子一个 warp 汇总力）：`run_fulda_v3/`，PLUMED 16 线程。
  v3 的正确性：`tests_pairs_181_v3.log`（12 passed，同样的界、20/20 逐位、续跑逐位）、`tests_molink_all_181_build_v3.log`（31 passed）。

每步额外开销（ms/步，base 0.1415；95 % 区间宽 ≤ ±0.0005，PLUMED ±0.003–0.04，见 log）：

| CV | 原生 CustomCVForce | **MOLINK v3** | MOLINK v2 | TorchForce 路径 A | PLUMED 1 线程 | PLUMED 16 线程 |
|---|---|---|---|---|---|---|
| φ/ψ | +0.018 | **+0.007** | +0.007 | +0.247 | +0.173 | +0.139 |
| coordination 900 对 | +0.007 | **+0.008** | +0.009 | +0.237 | +0.175 | +0.141 |
| coordination 1e4 对 | +0.011 | **+0.009** | +0.034 | +0.250 | +0.236 | +0.154 |
| coordination 1e5 对 | +0.021 | **+0.019** | +0.147 | +0.384 | +1.51 | +0.280 |
| coordination 4e5 对 | +0.054 | **+0.063** | +0.366 | +0.839 | +4.58 | +0.764 |

（v3 那一列和原生、TorchForce、PLUMED 16 线程来自同一次运行 `run_fulda_v3/`；PLUMED 1 线程和 v2 来自 `run_fulda/`，同列其他数两次之间差 ≤ 0.002。）

读法：
1. **v3 的 MOLINK coordination 和原生 CustomCVForce 同一水平**（1e5 对 0.019 vs 0.021，4e5 对 0.063 vs 0.054），
   比 TorchForce 路径 A 快 20 倍（1e5 对）、13 倍（4e5 对），比 16 线程 PLUMED 快 15 倍、12 倍。
2. v2 → v3 只改了归约和力的汇总方式（1e5 对 0.147 → 0.019）：v2 的瓶颈是"一个 block 归约 1e5 个数"和"每原子一个线程串行几百次"
   （由改动前后的差推断，没用 nsys 拆每个 kernel）。
3. 精度：4e5 对、以 s(crd) 为中心时，起始结构上的 bias 能量应接近 0：原生 4.3e-7、MOLINK 8.4e-8、TorchForce mixed 15.3 kJ/mol、
   PLUMED 7.8（PLUMED 的开关函数默认拉伸，定义不同）。TorchForce 的偏差对应 s 偏差约 5.5（相对 9e-4），推测是 float32 累加 4e5 项；
   MOLINK 用 double 累加（推断）。
4. φ/ψ 上 MOLINK 这里是 +0.007，11-04 是 +0.0038（`../2026-11-04_molink_vs_torch_5090/`）：那次是单独的 φ/ψ 模块，这次是通用的
   `ost_geom_bias`，差别来自哪里**没查**。
5. 局限：一个体系、一种 CV、静态 harmonic；只有 v3 在 PLUMED 16 线程下测了一次；没有 nsys 时间线；pairForceKernel 对行长很不均匀的
   情况（例如水合数那种几万 × 几十）没有测。

冒烟（181，2080 Ti，1 轮 × 100 步，**不作结论**）：`smoke_181/t1.out`。

## 第二个 CV：ALPHARMSD / ANTIBETARMSD（type drmsd，cv_kind 8；2026-11-07 傍晚，用户："继续往下做"）

- 模块（仍 0.3.0，`build_v4/`）：每个 segment 一个 block（alpha 链接 / antibeta 第二条 strand 平移、可选 strands cutoff，和
  `backends/torch/secondary.py` 同一定义），DRMSD 按 pair 固定顺序归约，RATIONAL 开关（q≈1 用 PLUMED 的二阶级数），每个 segment 的值
  进同一个部分和数组、30 个原子的梯度进梯度槽，力的汇总和 pair 共用（每原子一个 warp）。sum CV 两种（kind 7 / 8）可在一个模块里混用。
  `optimal` / `simple`（要 Kabsch 对齐，和用户说要换算法的 RMSD 同一件事）按名字拒绝。组装器 `_ss_entries`。
  改之前的源码：`ost_geom_bias.cu.v3`。
- 正确性（181，`tests/molink/test_molink_secondary.py`，`tests_ss_pairs_181_v4.log`）：DHFR，alpha 残基 0–59（55 段）、antibeta intra
  残基 0–39（561 段，带 / 不带 strands cutoff 0.9 nm）、加一个 coordination，起始结构 + 0.02 nm 噪声 20 帧：MOLINK vs TorchForce double
  E 1.8e-4（界 1.0e-3）、F 3.7e-4（界 1.2e-3）；读数 vs numpy 3e-14；5/5 逐位；optimal / simple 拒绝。
  整个 `tests/molink`：**34 passed**（`tests_molink_all_181_build_v4.log`）。
- 计时：`compare_ss.py` + `run_compare_ss.sh`（冒烟 `smoke_ss_181/`：beta 全残基 11,628 段；起始结构上三边 bias 能量 alpha
  1793.06189 / 1793.06195 / 1793.06225）。5090 结果见下一节。

### ALPHARMSD / ANTIBETARMSD 计时（fulda，RTX 5090，18:29–18:38；用户："跑"）

`run_compare_ss.sh`（v4，PLUMED 1 / 16 线程，`run_fulda_ss/`），然后 v5 只加了一处（strands cutoff 以外的 segment 直接写 0 并退出，
PLUMED 也跳过这些 segment；`tests_molink_all_181_build_v5.log` 34 passed，对拍数值不变），PLUMED 16 线程重测（`run_fulda_ss_v5/`）。
DHFR，10 轮 × 1000 步，随机顺序，相对 base 配对；95 % 区间 MOLINK / TorchForce ±0.0005 以内，PLUMED ±0.003–0.007。

| 每步额外 ms | **MOLINK v5** | MOLINK v4 | TorchForce 路径 A | PLUMED 1 线程 | PLUMED 16 线程 |
|---|---|---|---|---|---|
| ALPHARMSD（全部残基，drmsd） | **+0.049** | +0.048 | +0.311 | +0.952 | +0.224 |
| ANTIBETARMSD（intra 全部残基，11,628 段，strands cutoff 1.0 nm） | **+0.139** | +0.522 | +1.949 | +2.55 | +0.446 |

（v5 列、TorchForce、PLUMED 16 线程来自 `run_fulda_ss_v5/` 同一次运行；v4 和 PLUMED 1 线程来自 `run_fulda_ss/`，同一配置两次之间差 ≤ 0.01。）

- MOLINK 比 16 线程 PLUMED 快 4.6 倍（ALPHARMSD）、3.2 倍（ANTIBETARMSD），比 TorchForce 快 6.4 倍、14 倍。
- v4 时 ANTIBETARMSD 上 16 线程 PLUMED（+0.446）比 MOLINK（+0.522）快：v4 把 11,628 段全算了，PLUMED 跳过 cutoff 外的段。
- 起始结构上三边 bias 能量一致（ALPHARMSD 1793.06189 / 1793.06195 / 1793.06225 kJ/mol）。
- 局限：一个体系；没有 nsys；ANTIBETARMSD 没有 cutoff 时（全部段都算）MOLINK 的数是 v4 那样的量级（推断：v4 = 全算）。

## 没做 / 下一步

- **`build/molink/` 已换成 0.3.0（2026-11-07 17:49，用户："换"）**：换前查过 181 与 fulda 上没有进程映射这两个库；旧库备份在
  `build_molink_0.2.0_backup/`。`build.sh` 的产物和 `build_v3` 不逐字节相同（没查原因），所以用默认路径重跑：`tests/molink` 31 passed
  （`tests_molink_all_181_build_molink.log`），每个 Context 160 MiB（`vram_per_context_181.log` 末行）。
- MetaD 端到端在 coordination 上已跑（`../2026-11-07_metad_coordination/`）；RMSD（用户：要换算法，不急）没做；secondary structure 的
  optimal / simple 没做（同 RMSD）。
- **`build/molink/` 18:42 换成含 ALPHARMSD / ANTIBETARMSD 的版本（用户："可以"）**：换前 181 / fulda 无进程映射；17:49 的 coordination 版
  备份在 `build_molink_coord_1749_backup/`；默认路径重跑 `tests/molink` 34 passed（`tests_molink_all_181_build_molink_ss.log`）。
- 要不要上 CUDA Graphs：v3 每步只有 4 个 kernel + 1 次清零，开销已和原生同级，**目前看不出需要**（推断：没测 Graph 版本）。
