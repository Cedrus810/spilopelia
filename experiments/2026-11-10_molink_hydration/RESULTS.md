# MOLINK 腿 A1：原生 hydration（ost_geom_bias 0.5.0，cv_kind 10）（2026-11-10，181 / 2080 Ti）

方案：`docs/design_molink_leg.md` §3.2 的 A1；算法 = `spilopelia_GPU_CV_Atlas_2026-11-10.md` §3.1（warp 前缀积 / 后缀积）。
用户原话：2026-11-10 "我 觉得 不是不可以 我们往大做一做"；对"要我开工 A1 原生 hydration 吗？……"答"同意  毕竟问题麻烦是 邻居表的 对的 然后 plumedjax 就是  LAMMPS 的 我看完了"。

**状态：正确性完成（181）；5090 计时完成（fulda，用户 2026-11-10 "去 fulda 测性能"）。`build/molink/` 已换成 0.5.0**（用户 2026-11-10 "你这边可以开始了 收尾的开始收尾"；14:23 换，0.4.1 备份在 `build_molink_0.4.1_backup/`，`cmp` 与 `build_v1/` 相同；换后默认路径 `tests/molink` **62 passed，0 failed**，`tests_molink_all_181_build_molink_050.log`）。

## 语义

和 TorchForce 腿相同（contract §1.4）：N = Σ_i [1 − Π_j q_ij]，q = 1 − S = t³(10 − 15t + 6t²)，t = clamp((r² − r_on²)/(r_off² − r_on²), 0, 1)，
配对向量 x_j − x_i，CV 用 PBC 时做最小镜像；每次算全部 W × L 对，没有邻居表、没有预筛（邻居表 = A5，用户 11-02 挂起）。
唯一的数值差别：TorchForce 腿用 exp(Σ log max(q, 1e-30))（`torch.prod` 的反传会同步主机），模块里是精确乘积，
∂N/∂r²_ij = −(Π_{k≠j} q_ik)·dq_ij/dr² 由 warp 前缀积 × 后缀积（× 其它 32 道 tile 的积）得到，不做除法，所以某个 q = 0（饱和）时梯度精确为 0。
两者的值差每个溶剂原子 < ~1e-19（hydration.py 的误差界）。

## 改了什么

| 文件 | 说明 |
|---|---|
| `src/om_sampling/backends/molink/ost_geom_bias.cu` | 0.5.0：`hydKernel`（一个 warp 一个溶剂原子，每 warp 连续 8 个，每 block 4 warp，一个 block 只属于一个 CV；第 t 个 tile 的第 j 道 = 溶质原子 32t + j；溶剂原子的梯度用固定的 shuffle 树写进梯度槽；每 block 的 Σ(1 − Π) 按 warp 顺序写进 partials；每个溶质原子的梯度先在 shared 里按 warp 顺序合成 block 部分和）、`hydSoluteKernel`（一个 warp 一个溶质原子，lane 跨 block 步进 + 固定 shuffle 树）；`hyd_*` 配置键与校验；值走现有 `pairReduceKernel`，力走 `pairForceKernel`；无原子操作。改前版本 `ost_geom_bias.cu.0.4.1` |
| `src/om_sampling/runtime/molink_force.py` | `HYD_KINDS`、`_hyd_entries`；改前 `molink_force.py.0.4.1` |
| `tests/molink/test_molink_hydration.py`（新） | 12 个测试，见下 |
| `tests/molink/test_molink_geom.py` | `test_refusals` 的"没有模块"例子从 hydration 换成 combine（A2） |
| `tests/molink/test_molink_rmsd.py` | 越界 cv_kind 的例子 10 → 11、报错串 0..9 → 0..10 |
| 本目录 | `build.sh`（编到 `build_<tag>/`）、`run_tests_181.sh <tag> [pytest 参数]`、`diag_roundtrip.py/.log`、`ptxas_sm75.log`、日志 |

限制（create 时显式报错，不悄悄截断）：每个 hydration CV 的溶质原子 ≤ 256（8 个 tile；shared 里每 warp 一份溶质梯度累加器）。溶剂原子数不限。

ptxas（sm_75）：hydKernel 64 寄存器、栈 0 B、shared 24.9 KB；hydSoluteKernel 栈 0 B；kernel 参数 15.9 KB（< 32 KB）。

## 结果（`tests_hyd_181_v1b.log`：12 passed，28 s）

| 检查 | 结果 |
|---|---|
| DHFR 对拍（W = 7023 个水氧，不是 32 的倍数；L = 25（1 个 tile）和 70（3 个 tile，最后一个不满）两个窗口；另加一个和溶质共用原子的 coordination） | N 9.6–14.4 / 27–32.5；MOLINK mixed / double vs TorchForce double：E 5.0e-4（界 1.8e-3），F 1.1e-2（界 3.2e-2）；界 = 3 × TorchForce 自己 mixed vs double（E 6.0e-4，F 1.1e-2）+ 1e3 eps；读数 vs numpy 4.6e-13 |
| 确定性 | 同一坐标 5/5 次逐位相同（中间夹别的坐标） |
| 边界情形（33 个溶质原子 = 第 2 个 tile 只有 1 道；溶剂 0 被两个溶质原子饱和，溶剂 1 只被一个饱和、其它在窗口里，溶剂 2 在溶质 32 的窗口里），非周期 | E 4.1e-5（界 2.5e-4），F 7.8e-4（界 2.4e-3）；读数 vs numpy 3.6e-14；饱和的溶剂 0 / 1 在 MOLINK 上的力**精确为 0**：16/16 次 |
| 同上，周期（三斜盒，团簇放在晶胞角上，8/8 帧被拆到不同晶胞面） | E 1.7e-4（界 5.0e-4），F 5.0e-3（界 1.4e-2）；读数 vs numpy 9.2e-14；饱和力精确为 0：16/16 |
| 报错路径（8 条） | 每条按原因字符串核对：溶质 > 256、溶剂溶质重叠、r_on ≥ r_off、原子越界、hyd_nw 和原子数不符、列表长度、kind 10 缺条目、hyd_cv 指错 |
| SegmentRunner 续跑（hydration umbrella + schedule，周期盒） | 600 步一次跑完 vs 300 + 新 Context 续到 600：位置、速度、colvar 逐位相同；N 2.85–5.00 |

MOLINK double 和 mixed 对 TorchForce double 的差一样大（E 都是 5.0e-4）：模块按 ABI 拿到的坐标总是 float32，double Context 也一样（contract §7），差距由坐标精度决定，不是模块的算术。

### 第一次跑时的两个失败（`tests_hyd_181_v1.log`），都不是模块的问题

1. DHFR 的"读数 vs numpy ≤ 1e-9"只在第 0 帧失败（7.2e-6，其余帧 2.7e-13；coordination 5e-18）。读数走的是 TorchForce 腿的 float64 读数图，用的是 Context 读回的坐标。
   诊断（`diag_roundtrip.py`，`diag_roundtrip.log`）：**新建的 mixed CUDA Context 第一次 `setPositions` 后读回的坐标差 5.3e-7 nm，之后每次（包括再设一次第 0 帧）只差 1.4e-14；double 没有这个现象。**
   hydration 在窗口附近每对 |dN/dr| ≈ 37 /nm，5e-7 nm 正好给出 1e-5 量级的读数差；rmsd / gyrate 对坐标没这么敏感，所以以前没暴露。
   修法：测试里每个 Context 先设一次坐标（`_legs(..., warm)`，注释写了原因）。判据没改。
2. 周期那组"溶剂 1 只被一个溶质原子饱和"的构型只在 5/8 帧做出来（测试自己要求 ≥ 6，确认这种情形真的被测到）。改成从最孤立的溶质原子出发、搜索更多半径和方向后 8/8。判据没改。

## 回归

整个 `tests/molink` 在 `build_v1`（0.5.0）上：**62 passed，0 failed，218 s**（`tests_molink_all_181_v1.log`；= 换 0.4.1 后的 50 + 新增 12），
0.4.1 及更早的配置在 0.5.0 上照常通过。`build/molink/` 没换。

## 5090 计时（fulda，2026-11-10 13:37–13:38；用户："去 fulda 测性能"）

脚本 `compare_hyd.py`（照 11-08 `compare_rmsd.py` 的方法：DHFR 23,558 原子、mixed、所有 Context 并排、每轮随机顺序、10 轮 × 2000 步、
和同轮 base 配对相减、bootstrap 95 %）；`run_compare.sh`，模块 `build_v1/`。输出 `run_fulda/`（`run.out`、`compare.log`、`compare.json`、`env.txt`）。
开跑前 fulda load 0.00、GPU 0 %、2 MiB；跑完进程已退出。181 冒烟（2080 Ti，2 轮 × 200 步，只用来跑通脚本）在 `smoke_181/`。
hydration 没有 PLUMED 对应物、没有原生 mirror，所以只有 TorchForce 和 MOLINK 两条腿。

溶剂 = 全部 7023 个水氧，溶质 = 残基 20 起的前 L 个蛋白重原子，r_on 0.325 / r_off 0.375，harmonic。同一组坐标（crd）上两条腿的 bias 能量差：
L = 25 2.1e-6、64 2.8e-5、256 6.7e-5 kJ/mol。

每步额外开销（ms/步，base 0.141 ms/步；10 轮之间的抖动 ≤ 0.001）：

| L（对数） | MOLINK | TorchForce 路径 A（graphs 开） | 比 |
|---|---|---|---|
| 25（1.76e5 对） | **+0.0695** [0.0694, 0.0696] | +0.2628 | 3.8× |
| 64（4.49e5 对） | **+0.1278** [0.1277, 0.1280] | +0.3169 | 2.5× |
| 256（1.80e6 对） | **+0.4815** [0.4813, 0.4816] | +0.5910 | 1.2× |

- MOLINK 的开销随对数近似线性：每对约 0.39 / 0.28 / 0.27 ns。同卡的 coordination（11-07）是 1e5 对 +0.019、4e5 对 +0.063（约 0.16–0.19 ns / 对），hydration 每对贵 1.5–2 倍。
- TorchForce 有约 0.16 ms 的插件底价（11-02），所以 L 小时差距大；L = 256 时 MOLINK 只快 1.2 倍。
- 为什么 L 大时 MOLINK 不占优：**没拆**（没跑 nsys / 分段计时），候选见"未确认"。

## PLUMED 对照（用户 2026-11-10："加plumed 比一下？" → "对拍 然后对比"）

PLUMED 没有 hydration CV；`hyd_plumed.py` 用 2.10 的矩阵 action 拼出同一个定义：`CONTACT_MATRIX`（CUSTOM 开关函数 = 我们的
quintic S(r²)，变量 x2，D_MAX = r_off，NOSTRETCH；r_off 外严格为 0，所以 D_MAX 不改定义）→ `CUSTOM` log(max(1 − S, 1e-30))
→ `MATRIX_VECTOR_PRODUCT` 乘 `ONES` → `CUSTOM` 1 − exp → `SUM`。

**对拍（181，`plumed4dev`，`parity_plumed.py` / `parity_plumed.log`；DHFR 4 帧，W = 7023，L = 25 / 64 / 256，harmonic）：通过。**
CV 值 PLUMED vs numpy 7.6e-11（N 10–94）；bias 能量 PLUMED vs TorchForce double 6.2e-9（|E| ≤ 3680 kJ/mol）；力 1.0e-7（|F| ≤ 7866）。
都是 double，相对差 1e-11–1e-12，是舍入级；对照：TorchForce mixed vs double 能量 8.2e-3、力 0.11。所以这个输入算的就是同一个量。

**计时没做成**：
- 181 冒烟（`smoke_181_plumed/t*.out`）：openmm-plumed 用的 `plumed_portable` 报 `Action "CONTACT_MATRIX" is not known ... module "adjmat"`。
  它在 10-31 编的时候按 configure 默认关了可选模块（`../2026-10-30_openmm_plumed/plumed_portable_configure.log`："Optional modules are disabled by default"）。
  Claude 之前用 `strings` 在这份库里查到 `CONTACT_MATRIX`，就说它有这个 action，这个判断是错的（字符串出现在"已知 action / 所属模块"的表里，不代表模块编进去了）。
- fulda 用不了 `plumed4dev`（有 adjmat）：`objdump -T` 显示它要 GLIBC_2.43 / 2.44（系统 libm 提供），fulda 是 2.39；带上 openmm_dev 的库路径后 fftw / lapack / blas 都能找到，只缺 libmpi（`plumed4dev` 用 181 的 `mpic++` 编、链接 MPI）。（2026-11-10 在 fulda 上只读核对；Claude 第一次查时没带 openmm_dev 的库路径，误报为"另缺 fftw、lapack、blas"，已更正。）
- 181 有 `plumed4dev` 和链接它的 openmm-plumed（`../2026-10-30_openmm_plumed/build/`），但 2080 Ti 上的性能数不能下结论（项目 CLAUDE.md）。
- 181 上 `plumed driver` 单线程一帧（三个 CV 一起）约 0.30 s（`parity_plumed/driver.log`，"Calculating (forward loop)" 4 次共 1.19 s）；只作量级参考，不是 MD 里的计时。

**决定（用户 2026-11-10）："那就不测它。 继续"**：hydration 不做 PLUMED 计时对照，不为此重编 PLUMED。对拍结果和 `hyd_plumed.py` 留作记录。

## 没做

- MOLINK hydration 开销的拆分（nsys / 分段计时），以及按拆分结果做的优化。
- 溶质 > 256 的 CV（要换累加方式；HSP90 是 L = 25）。
- 预筛 / 邻居表（A5，挂起）。

## 未确认（Claude 推断）

- mixed Context 第一次 `setPositions` 丢精度的原因（OpenMM 内部，猜是第一次设坐标时 posq 的修正量还没建立）没查源码；只确认了现象和它只影响第一次。
- 每 warp 8 个溶剂原子、每 block 4 个 warp 是随手定的，没调；W = 16,549（HSP90）时 518 个 block。
- L 大时每对开销没有下降、比 coordination 贵的原因，候选（都没测）：全部用 double 算（5090 是消费级卡，FP64 吞吐低）；每个溶剂原子每个 tile 两遍算 q、每遍约 18 次 double shuffle（乘积树 + 前缀 / 后缀扫描）；第二遍里"其它 tile 的积"是 O(T²)；溶质梯度先进 shared 再按 block 写部分和、再由 hydSoluteKernel 归约。Atlas §6.3 提的"FP32 算对 + FP64 部分和"是一个可测的候选。
- HSP90 的 W = 16,549、L = 25（4.1e5 对）没测；按 L = 64（4.5e5 对）这一行估约 +0.13 ms/步，只是按对数线性外推。
