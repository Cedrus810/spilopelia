# MOLINK 腿 A4：ALPHARMSD / ANTIBETARMSD 的 OPTIMAL / SIMPLE（ost_geom_bias 0.8.1）（2026-11-13，181 / 2080 Ti）

**版本号**：开发和下面所有测试、计时用的 `build_v1/` 里，模块自报 0.9.0。用户 2026-11-13 "落盘 然后 （版本号太快了。。。）要不是实在用小数点后第二位吧"
之后改为 **0.8.1**：源码只改了版本号字符串和注释（`ost_geom_bias.cu.v1_labelled_0.9.0` 对比），重编为 `build_v2/` 并换进 `build/molink/`（末节）。

方案：`docs/design_molink_leg.md` §3.2 的 A4（= §3.1 的 R3）。用户原话：2026-11-13 "继续往下搞"；Claude 问是"A4 写代码"还是"论文框架"，用户选 **"A4 写代码"**。

**状态：正确性完成（181）；5090 计时完成（fulda，用户 2026-11-13 "跑起来"）。**`build/molink/` 已换成 0.8.1**（末节）。**

## 语义（和 TorchForce 腿相同，contract §1.3，`backends/torch/secondary.py` + `rmsd.segment_msd`）

段的准备不变（ALPHARMSD 链式接整体、ANTIBETARMSD 平移第二条 strand、strands cutoff）；段到理想参考的距离 = RMSD D = sqrt(MSD)，
align = displace = 1/30（PLUMED RMSD 语义）：两边都按均值求中心；OPTIMAL 的旋转来自 PLUMED 4×4 四元数矩阵最低特征值的特征向量（`jacobi4`，同 msdKernel），SIMPLE 不旋转；
MSD = (1/30) Σ |x_i − c − R y_i|² 直接求和；w′ = w，旋转视为常数（Hellmann–Feynman，同 segment_msd）。开关函数、strands cutoff 与 DRMSD 相同。

## 实现

| 部分 | 做法 |
|---|---|
| 配置 | 可选键 `ss_type`（每个 SS CV 一个：0 drmsd、1 optimal、2 simple；没有这个键时全是 drmsd，0.8.0 的配置不变） |
| 参考坐标 | 按均值求中心后接在 device 的 `ss_ref`（DRMSD 参考距离）后面上传（`ss_xoff`） |
| kernel | 新 `ssRmsdKernel`：每段一个 32 线程的 block，线程 0 做段准备、30 原子的求和与 Jacobi，线程 0..29 写梯度；梯度槽和 DRMSD 段相同，由 pairForceKernel 收集 |
| 为什么单独一个 kernel | 塞进 ssKernel 时它从 72 寄存器、栈 0 涨到 152 寄存器、栈 256 B，会拖慢已经计过时的 DRMSD；拆开后 ssKernel 不变（72 / 0），ssRmsdKernel 152 / 256 B（和 msdKernel 同级）。两个 kernel 各自跳过另一种 type 的段，只在模块里有这种段时才启动 |
| 段准备 | 从 ssKernel 提出 `ssPrepare` / `ssZero`、开关函数提成 `ssSwitch`（DRMSD 的算术没变） |
| 确定性 | 无原子操作 |

改了的文件：`src/om_sampling/backends/molink/ost_geom_bias.cu`（0.8.1；改前 `ost_geom_bias.cu.0.8.0`）、`src/om_sampling/runtime/molink_force.py`（`SS_TYPES`、`_ss_entries` 不再拒绝 optimal / simple；改前 `molink_force.py.0.8.0`）、
`tests/molink/test_molink_secondary.py`（对拍按 drmsd / optimal / simple / mixed 参数化；删掉"拒绝 optimal / simple"的测试；新增 DHFR runner 测试、`ss_type` 报错测试）。

## 结果（`tests_ss_181_v1c.log`：7 passed）

DHFR（周期）：alpharmsd 残基 0..59（55 段）、antibetarmsd intra 残基 0..39（561 段）有 / 无 strands cutoff、coordination；20 组坐标（crd + N(0, 0.02 nm)）。
界 = 3 × TorchForce 自己 mixed vs double 的差 + 1e3 eps（同 M1–A3）。

| type | MOLINK mixed / double vs TorchForce double | 读数 vs numpy | 确定性 |
|---|---|---|---|
| drmsd（回归） | E 1.8e-4（界 1.0e-3），F 3.7e-4（界 1.2e-3） | 3.2e-14 | 5/5 |
| optimal | E 2.3e-4（界 1.4e-3），F 8.1e-4（界 2.5e-3） | 3.6e-14 | 5/5 |
| simple | E 5.9e-5（界 1.5e-3），F 1.9e-4（界 5.6e-4） | 3.2e-14 | 5/5 |
| mixed（alpha optimal、beta simple、betac drmsd，两个段 kernel 都启动） | E 2.3e-4（界 1.4e-3），F 8.2e-4（界 2.5e-3） | 3.6e-14 | 5/5 |

- `ss_type` 报错（2 条）：取值 3、长度不符，按原因字符串核对；0 / 1 / 2 都能建。
- runner（DHFR、PME、mixed、`DeterministicForces`，alpharmsd optimal umbrella + schedule）：两个新建 Context 走同样的 API 序列，到第 100 步的 colvar 5 行逐位相同。**续跑之后不逐位**，见下节。

## 发现：DHFR 上续跑不逐位，所有后端都一样（不是 A4 的问题）

第一版 runner 测试照其它 MOLINK 测试写成"200 步一次跑完 vs 100 + 续跑到 200，逐位相同"，在 DHFR 上没过。
- 不设 `DeterministicForces`：末态位置差 4.2e-5（`tests_ss_181_v1.log`）；设了之后 3.0e-6（`tests_ss_runner_181_v1b.log`）。
- 两份 colvar 到第 100 步（续跑点）逐位相同，**第 125 步（续跑后第一行）开始不同**。
- 对照（`diag_resume.py` / `diag_resume.log`，同样流程，DHFR，`DeterministicForces`）：MOLINK 距离 CV、**TorchForce 距离 CV（完全不经过 MOLINK）**、alpharmsd drmsd（0.3.0 起就有的代码）、alpharmsd optimal，四种都在第 125 步开始不同，末态位置差 2.6e-6–5.7e-6。

所以这是 DHFR / PME 上 SegmentRunner + OpenMM checkpoint 续跑本身的性质，和模块无关。**原因没查**（候选：读 checkpoint 后 OpenMM CUDA 的原子重排 / 分子平移时机与不中断的运行不同，导致 float32 坐标舍入不同；没有验证）。
以前"续跑逐位"的证据来自 ala2 和自由粒子（MOLINK 各测试文件），DHFR 这类大体系上没测过。A4 的 runner 测试因此只断言续跑点之前逐位相同，续跑之后的差值打印出来。

## 回归

整个 `tests/molink` 在 `build_v1`（0.8.1）+ molink `np-20261110T155946` 上：**109 passed，0 failed**（`tests_molink_all_181_v1.log`，181，436 s；= 0.8.0 的 105 − 原 secondary 3 个 + 现 7 个）。

## 计时脚本冒烟（181，2080 Ti，2 轮 × 200 步，只用来跑通脚本，不作性能结论）

`compare_ssrmsd.py` / `run_compare.sh`（照 11-07 `compare_ss.py`；用例 alpha drmsd / optimal / simple 覆盖全部蛋白残基、beta intra（strands cutoff 1.0 nm，11,628 段）drmsd / optimal；腿 TorchForce 路径 A、MOLINK、openmm-plumed `plumed_portable`）。
冒烟只跑 optimal 两个用例（`smoke_181/`，exit 0）。三条腿在 crd 的 bias 能量差：alpha optimal 1.7e-4 kJ/mol（|E| 1113），beta optimal 1.7e-10（|E| 6e-9，harmonic 中心取 s(crd)）。
第一次冒烟因 CV 名带下划线报错（CV 名只能是字母和数字），改名后通过。

## 5090 计时（fulda，2026-11-13 14:13–14:28；用户："跑起来"）

`run_compare.sh run_fulda --rounds 10 --steps 2000`（PID 762001，`pids_fulda.txt`；模块 `build_v1/`，molink `np-20261110T155946`）；DHFR 23,558 原子、mixed，10 轮 × 2000 步，
和同轮 base 配对相减，bootstrap 95 %（区间宽 ≤ ±0.0006 ms，PLUMED ≤ ±0.04）。开跑前 fulda load 0.00、GPU 0 %、2 MiB；三种线程数 exit 0，跑完进程已退出。base 0.1413–0.1419 ms/步。
三条腿在 crd 的 bias 能量差：alpha drmsd 3.6e-4、optimal 1.7e-4、simple 9.7e-6 kJ/mol（|E| 1793 / 1113 / 122）；beta drmsd 1.1e-11、optimal 1.7e-10（harmonic 中心取 s(crd)，|E| ≤ 7e-9）。
输出 `run_fulda/`（`compare_t{1,8,16}.log/.json`、`t*.out`、`env.txt`）。

每步额外开销（ms/步）：

| 用例 | MOLINK | TorchForce 路径 A（graphs 开） | openmm-plumed 1 / 8 / 16 线程 |
|---|---|---|---|
| alpha drmsd（对照） | **+0.049** | +0.312 | +0.942 / +0.247 / +0.210 |
| alpha optimal | **+0.076** | +0.485 | +0.868 / +0.285 / +0.225 |
| alpha simple | **+0.036** | +0.294 | +0.532 / +0.201 / +0.192 |
| beta drmsd（对照，11,628 段） | **+0.141** | +1.949 | +2.562 / +0.721 / +0.452 |
| beta optimal（11,628 段） | **+0.298** | +1.491 | +3.071 / +0.769 / +0.447 |

- DRMSD 两行和 11-07 同卡的数（alpha +0.049、beta +0.139，`experiments/2026-11-07_molink_coordination/RESULTS.md`）一致：拆出 ssRmsdKernel 后 DRMSD 没变慢。
- optimal：MOLINK 比 TorchForce 快 6.4×（alpha）/ 5.0×（beta），比 PLUMED 最快的线程数（16）快 3.0× / 1.5×；simple：比 TorchForce 快 8.3×，比 PLUMED-16 快 5.4×。
- beta optimal 只比 PLUMED-16 快 1.5×，是这批里最弱的一项。ssRmsdKernel 每段在一个线程上做 double 的 Jacobi，5090 的 FP64 吞吐低；它比 beta drmsd 贵约 0.16 ms/步，但具体哪部分占时间没拆（nsys 没跑），是 E2 的候选。
- PLUMED 在这些用例上随线程数明显变快（1 → 16 线程约 4–6 倍），和 RMSD / PATHMSD 那几批不同。

## 没做

- DHFR 上续跑不逐位的原因。
- 和 `plumed driver` 的 double 精度直接对拍（只有 mixed Context 里 bias 能量的三腿对照）。

## 未确认（Claude 推断）

- ssRmsdKernel 每段 Jacobi 在线程 0 上做（double）；11,628 段时在 5090（FP64 吞吐低）上会不会很贵：没测。2080 Ti 冒烟（2 轮）里 beta optimal 的 MOLINK 开销约 +0.89 ms/步；冒烟没跑 drmsd，没有同轮对照，这个数只说明量级。

## `build/molink/` 换成 0.8.1（用户 2026-11-13 "落盘"，回答"要把 `build/molink/` 换成 0.9.0 吗？"；同一句里把版本号改成 0.8.1）

14:57 换，0.8.0 备份在 `build_molink_0.8.0_backup/`，`cmp` 与 `build_v2/`（0.8.1）相同。换后默认路径（旧 molink 构建 `ldr-20261104T163859`，`run_tests_181_default.sh`）整个 `tests/molink`：
**101 passed，8 skipped，0 failed**（`tests_molink_all_181_build_molink_081.log`，8.5 分钟）；8 个 skipped 是邻居表测试（旧构建没有 `addNeighborList`）。
