# C3–C5 加速第一步：模块内分流（0.8.17 候选，2026-11-24）

用户 11-24："是的 走 c3-5    开始处理"；fulda 上跑，用户"泡 fulda"（= 跑）。

## 来由

11-22 在 5090 上用 0.8.15 测 C5 的 nsys（`../2026-11-22_geombias_split/v3/v8_C5/prof.sqlite`），单步时间线显示：
- MOLINK 模块的全部 kernel 都在 Context 的主流（s7）上，排在 `findBlocksWithInteractions` 之后、`computeBondedForces` / `computeNonbonded` 之前，一个接一个串行跑；
- 那一步里这段从 195 µs 到 314 µs，约 119 µs，全在关键路径上；
- 依次是 gather 3.4、pairShared 6.7、pairValue 1.9、msd 15.5、hyd 27.4、hydSolute 3.6、pairReduce 1.7、path 2.7、geomBias 35.3、pathGrad 0.9、pairForce 14.7、scatter 1.7 µs。

## 改法（`src/om_sampling/backends/molink/ost_geom_bias.cu` 0.8.17；0.8.16 源码备份 `ost_geom_bias_0.8.16.cu`）

- msd、水合（mask → hyd → hydSolute）、Steinhardt（CSR → centre → local → sum）这三条链各自写 `pair_val`、`pair_grad`、`hyd_gpart` 里互不重叠的区段，彼此独立。
- 现在它们各放一条模块自己的流：在主流上记一个 fork 事件，各分支流等这个事件再开跑；pair / ss 仍在主流上。
- 汇合：`pairReduce` 和 `path` 之前等 msd 和水合，geomBias 之前等 Steinhardt。
- 分支有活才分流。流和事件在第一次 enqueue 时创建，模块析构时销毁。kernel 本身没改。
- 顺手删掉了 0.8.16 torsion 角度分支里没用到的 `A`、`B` 声明。

构建：`build_v1/`。编译 0 个警告。

## fulda RTX 5090（11:41–11:46，PID 2415058，`run_fulda.sh`，日志 `run_fulda.log`）

**逐位**：0.8.17 对 0.8.16（= `build/molink`），10 个 PTP1B 变体 × 5 个构型（`bitwise.py`、`bitwise_extra.py`，含墙和嵌套 combine），能量和力**全部逐位相同**。

**整步**：nsys 3,000 步，跳过前 300 步，wall/step 中位数，µs：

| 层 | 0.8.16 | 0.8.17 | 差 |
|---|---|---|---|
| C1（dwpd、rwpd） | 192.8 | 194.0 | +1.2 |
| C2 | 203.7 | 204.6 | +0.9 |
| C3 | 214.8 | 206.7 | **−8.1** |
| C3 + cvpath | 220.9 | 215.2 | −5.7 |
| C3 + pathmsd | 218.2 | 212.3 | −5.9 |
| C5 | 270.4 | 250.7 | **−19.7（−7.3%）** |

- C5 省了 19.7 µs，比按串行链推算的约 40 µs 少。原因见下面的时间线分析。
- C1 / C2 的 +1.2 / +0.9 µs 在误差内（用户 11-24 "这俩是误差"）：每层只跑了一次，单次运行内 p10–p90 的跨度约 90 µs。之前写的"fork / join 事件的开销"没有证据支持，已撤回。
- 每个数只有一次运行，没有重复轮次，也没有误差区间。

## 0.8.17 下 C5 的单步时间线（5090，取中位数长度的一步，250.8 µs；`nsys/m0817/v8_C5/prof.sqlite`）

时间是该步内的 µs，括号里是持续时长：
- 并行段（100–139 µs）：主流 s7 上 pairShared 100.0–114.6（14.6）、pairValue（4.5）；msd 在 s14，101.8–130.5（28.7）；hyd 在 s15，102.7–135.5（32.8），接着 hydSolute（3.5）；PME 的 FFT / gridInterpolate 同时在 s13 上跑。
  这些 kernel 同时跑时，各自都比串行时慢：msd 15.5 → 28.7，hyd 27.4 → 32.8，pairShared 6.7 → 14.6。所以并行段的长度由水合链决定（约 37 µs）。
- 汇合之后在主流上串行（140–187 µs，约 47 µs）：pairReduce 1.7、path 2.7、geomBias **24.0**（0.8.15 时 35.3）、pathGrad 0.9、pairForce **14.6**、scatter 1.8。
- 然后是 OpenMM 自己的 computeBonded 7.5 和 computeNonbonded 53.1，它们排在 MOLINK 之后，与 MOLINK 链串行。

MOLINK 在关键路径上的部分，从 gather 到 scatter 大约 100 µs（87.6 → 187.1），其中：

| 项 | µs | 可动的人 |
|---|---|---|
| 水合链（并行段的瓶颈） | ~37 | openmm-ES（hyd kernel 本身） |
| geomBias | 24.0 | openmm-ES |
| pairForce | 14.6 | openmm-ES |
| gather + 汇合前的空隙 | ~12 | 插件 / 主流排队 |
| 整条 MOLINK 链与 computeNonbonded（53 µs）串行 | 最多约 50 | molink（插件把汇合点后移，让 MOLINK 链和 nonbonded 并行） |

## 交给 molink 的需求（2026-11-24，用户"你 告诉对面 molink 怎么维护    （但是要保持 molink 的 通用性"）

已发给 molink-bb：MOLINKForce 加一个可选的异步执行开关（默认关）。
- 在 OpenMM 的 ForcePreComputation 里，把 gather → 模块 → scatter 放到侧流上跑，力和能量写进私有缓冲；在 ForcePostComputation 里汇合，再加进 OpenMM 的力缓冲、返回能量。两个钩子都已在 OpenMM 8.5.2 的 `include/openmm/common/ComputeContext.h:326 / :337 / :748` 核实存在。
- 遵守 groups 掩码。
- 用 OpenMM 邻居对的模块在 manifest 里声明依赖，声明了的走同步路径。
- 验收：开 / 关逐位比较。
- 按 C5 时间线推算最多省约 50 µs/步，没测。

要不要做、什么时候排，由 molink 和用户定。

## v2：hydKernel 优化（2026-11-24，用户"2. 水合链…可以修 然后  继续   往下推"；源码 0.8.17，构建 `build_v2/`）

PTP1B 的水合 CV 是 14,659 个水氧 × 20 个口袋原子：只有 1 个 tile，全对模式，每个 warp 依次处理 8 个水。11-22 的 ncu（`../2026-11-22_hyd_ncu/`）显示，它只填满 0.43 个 wave，发射槽只忙了 2%，是少数活跃单元上的 FP64 串行链在限速。改法都不改变数值：
1. **float 预筛**：半径取 (r_off + 1e-3 nm)²，和 Steinhardt 0.8.3 的 `stNearR` 同一个理由。被筛掉的配对，其双精度距离一定大于 r_off，此时 hyd_q 恰好给出 q = 1、dq = 0；所以对筛掉的配对，直接跳过 FP64 的最小镜像和多项式。
2. 一个 tile 里所有 q 都恰好是 1 时，乘积就恰好是 1，跳过 5 级 shuffle 乘积树。
3. 第二遍跳过没有任何 lane 落在开关窗口内的 tile：这些 tile 的贡献都是 ±0，加不加结果一样。

**逐位**（v2 对 0.8.16）：
- 8 个主变体（C1 到 C5，含 cvpath、pathmsd），在 181 上逐位相同（`run_bw181.sh`）。
- 墙、嵌套 combine 两个变体：181 上那一轮建 CUDA Context 时报 "No compatible CUDA device is available"（当时 181 被别的项目的 6 个进程占用，10.8 GB 显存），改在 fulda 上同一张卡跑两个版本，逐位相同（`run_bwx_fulda.sh`，12:31）。

**fulda 5090 nsys**（`run_fulda2.sh`，12:23–12:30，PID 2420040；用户"nsys 全区 fulda"），wall/step 中位数，µs：

| 层 | 0.8.16 | 0.8.17 v1（分流） | 0.8.17 v2（+ 水合） |
|---|---|---|---|
| C1 | 192.5 | 193.8 | 194.2 |
| C2 | 203.7 | 204.7 | 204.9 |
| C3 | 214.7 | 206.8 | 206.5 |
| C3 + cvpath | 221.2 | 215.0 | 215.0 |
| C3 + pathmsd | 218.2 | 212.0 | 212.2 |
| **C5** | **270.0** | 250.2 | **233.7（−36.3，−13.4%）** |

C5 各 kernel 的 µs/步（并行时会互相挤，所以和串行时不能直接相加）：

| kernel | 0.8.16 | v1 | v2 |
|---|---|---|---|
| hydKernel | 28.2 | 32.1 | **11.9** |
| msdKernel | 16.0 | 29.1 | 17.8 |
| geomBiasKernel | 24.0 | 24.1 | 24.1 |
| pairForceKernel | 14.6 | 14.6 | 14.7 |
| pairSharedKernel | 7.1 | 13.9 | 9.1 |
| hydSoluteKernel | 3.5 | 3.5 | 4.1 |

- 0.8.16 这一列和上午第一轮（`run_fulda.sh`）的同一组差不到 0.5 µs（C5 270.4 / 270.0，C3 214.8 / 214.7）。
- C1 / C2 上 v1、v2 比 0.8.16 慢 1.0–1.7 µs。上午第一轮也是这个方向（+1.2 / +0.9），这次第二次独立运行再次出现。用户上午判断这是误差；两轮同向说明可能是真实的约 1 µs 开销（只有一条分支时 fork / join 事件也在跑），但没有做能区分的检查，没定论。
- v2 之后，C5 并行段最长的是 msd（17.8），汇合后串行的部分还是 geomBias 24 + pairForce 14.7。

## v3：pairForce 按条目数拆分（2026-11-24 12:3x，用户"可以"；构建 `build_v3/`）

- C5 的 pairForce 原来是每个"行"（一个要加力的原子）一个 warp，用 FP64 shuffle 树求和。14,659 个水原子每个只有一条条目（来自水合），每个也占一个 warp。
- 现在 create 时按条目数把行分成两张表 `row1` / `rowM`（设备整数槽 38 / 39）：只有一条的行用 `pairForceRow1Kernel`，一个线程一行，表达式和原来一样；其余的行仍用 warp kernel。
- 为什么数值不变：原 kernel 里其他 lane 经 shuffle 树加进来的都是 +0.0；acc 从 +0.0 开始，acc -= d·g 不会得到 −0.0；所以加不加这些 0 结果一样。每个原子只在一行里，所以每个原子的力只加一次，时机也不变。

fulda 5090（`run_fulda3.sh`，12:37–12:39）：
- **逐位**：10 个变体，v3 对 0.8.16 全部逐位相同（同一张卡）。
- **nsys**（wall/step 中位数，µs）：

| 层 | 0.8.16 | v2 | v3 |
|---|---|---|---|
| C3 | 214.7 | 206.5 | 208.2 |
| C5 | 270.0 | 233.7 | **223.4（总 −46.6，−17.3%）** |

- C5 的 pairForce：14.7 → 3.35（warp kernel，只剩多条目的行）+ 1.39（单条目 kernel）µs。
- C3 比 v2 多 1.7 µs，可能是多出的那次 kernel 发射，也可能是运行间的差别；只有一次运行，没查。

13:00 的全量回归（`at13.sh` → `run_regress.sh`）在 12:40 改成测 `build_v3`（原来是 `build_v2`）。

## 全量回归（`build_v3`，fulda，2026-11-24 12:47–12:54，PID 2429196；用户"好了  fulda跑完了   你全量回收"）

13:00 的触发器（181 上的 PID 2319182）按 PID 核对后提前停掉；181 的 GPU 当时有别的项目在用，所以直接在 fulda 上跑 `run_regress.sh fulda`。开跑前 fulda 的 GPU 上没有计算进程。
`tests/molink` 默认路径，**208 passed**，6 分 47 秒，rc 0（日志 `regress_fulda.log`，在 fulda 上读）。和 11-23 0.8.16 在 181 上的回归测试数相同（208 passed，那次 17 分钟）。

## v4 / v5：msdKernel（2026-11-24 17:2x–17:51，用户"好了 我们继续往下干"；构建 `build_v4/`、`build_v5/`，源码备份 `ost_geom_bias_0.8.17v3.cu`、`_0.8.17v5.cu`）

C5 的 msd 是 11 个块：1 个 6 原子的 RMSD（rwpd），加上 10 个 54 原子的 PATHMSD 帧；每块 256 个线程。
- **v4**：block_reduce 跳过 h ≥ n 的层。各部分和从 +0.0 开始，永远不是 −0.0，这些层只给它们加 +0.0。h < 32 的层改在 warp 0 里用 shuffle 做，操作数和顺序都和原来一样。链式整合的扫描只更新前 n − base 个用到的槽，跳过 off ≥ n − base 的层。
- **v5**：block_reduce 的值个数改成编译期常量，几个值的 shuffle / 加法链可以交错执行。

**逐位**：v4、v5 对 0.8.16 的 10 个变体，181（2080 Ti，`run_bw181_v4.sh` / `_v5.sh`）和 fulda（5090，`run_fulda4.sh` / `5.sh`）上全部逐位相同。

**分段计时**（诊断副本 `msd_clock/ost_geom_bias_clock.cu` = v4 加 clock64 探针，不是候选；5090，各块线程 0 在第 1000 / 2000 次调用记的周期数，`msd_clock/run_clock.log`）：

| 段 | C1，6 原子块 | C5，54 原子块（并发时） |
|---|---|---|
| 读位置 + 链式整合 | 5.3k | 9–18k |
| 质心归约 | 2.4k | 3.0–3.8k |
| 旋转归约（9 个值） | 6.4k | 7.4–8.5k |
| **线程 0 QCP** | **16.5k** | **14.7–15.0k** |
| MSD 归约（4 个值） | 4.2k | 5.0–7.0k |
| 线程 0 收尾 + 梯度 | 3.1k | 3.0–4.0k |
| 合计 | 38k（13.1 µs） | 44–55k（15–19 µs） |

QCP 主要是串行的 Newton 迭代。迭代起点或步骤一变，结果末位就会变，所以保持逐位不变时这块压不动。

**nsys**（fulda 5090，msdKernel µs/步，整步 wall/step 中位数 µs；每个数只跑一次）：

| 层 | v3 msd | v4 msd | v5 msd | v3 整步 | v4 整步 | v5 整步 |
|---|---|---|---|---|---|---|
| C1 | 16.28 | 14.15 / 14.20 | **12.32** | 193.3 | 192.7 / 192.7 | **191.8** |
| C3 + pathmsd | 16.31 | 14.89 / 14.97 | **13.23** | 213.8 | 212.0 / 212.8 | **211.1** |
| C5 | 17.81 | 16.39 / 16.42 | **15.13** | 223.0 | 222.7 / 223.6 | 223.0 |

- 表中 v4 的两个数，分别来自 `run_fulda4.sh` 和 `run_fulda5.sh`。
- msdKernel 少了 2.7–4.0 µs。C1 和 C3 + pathmsd 整步约少 1.5–2.7 µs。C5 整步没变（在运行间差别以内）：C5 的并行段里，水合链（hyd 11.9 + hydSolute 约 4）和 msd 差不多长，单压 msd 缩短不了整个并行段。
- msd 在逐位不变前提下剩下的：QCP 约 15k 周期（约 5 µs），还有读位置的访存延迟。

## v5 全量回归 + MOLINK 异步执行 × PTP1B（2026-11-24 19:48–20:13，fulda，用户"跑"）

**全量回归**：`run_regress_v5.sh fulda`（`build_v5`），`tests/molink` **208 passed**，rc 0，用时 18 分 47 秒（日志 `regress_v5_fulda.log`）。v3 那次是 6 分 47 秒。为什么慢了这么多不知道：开跑时 GPU 上没有计算进程，跑的过程中没有监看。

**异步执行**：
- 用 molink 的构建 `async-20261124T174236` 加 `build_v5`。`bench.worker` 新增可选键 `molink_async`（默认关），开了就在建 Context 之前对 MOLINKForce 调 `setAsyncExecution(True)`。
- 冒烟（181，`smoke_async181.sh`）：C5 parity 模式下，开、关异步的能量（958.3511743763314）和力逐位相同。
- fulda 5090 计时（`run_fulda_async.sh`）：nsys 3,000 步，跳过前 300 步，每个数只跑一次；wall/step 中位数，µs：

| 层 | 同步 | 异步 | 差 |
|---|---|---|---|
| C1 | 192.1 | 184.7 | −7.4 |
| C2 | 202.9 | 187.5 | −15.4 |
| C3 | 206.7 | 192.7 | −14.0 |
| C3 + cvpath | 214.2 | 199.2 | −15.0 |
| C3 + pathmsd | 211.2 | 199.1 | −12.1 |
| C5 | 223.2 | 216.7 | **−6.5** |

- 和 0.8.16 同步相比，C5 270.0 → 216.7 µs（−19.7%），C3 214.7 → 192.7（−10.2%）。
- C5 的收益比按时间线推算的"最多约 50 µs"小得多。C5 异步的 p10 是 199.9，中位数是 216.7，分布很宽。原因没查；时间线在 `nsys_async/async{0,1}/v8_C5/prof.sqlite`。

### 为什么 C5 开了异步只省 6.5 µs（2026-11-24 晚，用户"可以"；只读分析）

读的是 `nsys_async/async{0,1}/v8_C5/prof.sqlite`，取每步耗时等于中位数的一步。脚本 `nsys_async/timeline.py`，输出 `nsys_async/tl_C5_async{0,1}.txt`，单位 µs。

| | 同步（223.2） | 异步（216.7） |
|---|---|---|
| MOLINK：gather 开始 → scatter 结束 | 87.9 → 161.3（73） | 84.1 → 214.2（**130**） |
| 汇合前的并行段（gather 结束 → pairReduce 开始） | 94.7 → 122.1（27） | 92.1 → 174.2（**82**） |
| 汇合后串行（pairReduce → scatter） | 122.1 → 161.3（39） | 174.2 → 214.2（40） |
| computeBonded + computeNonbonded | 161.5 → 222.9，排在 MOLINK 后面 | 92.4 → 171.5，和 MOLINK 并行 |

同时跑的 kernel 互相挤，各自都变慢了（同步 → 异步）：
- hydKernel 13.7 → **54.8**，pairSharedKernel 8.9 → 24.2，msdKernel 14.8 → 19.3；
- computeNonbonded 53.5 → 63.1，一次 regular_fft 3.8 → 35.6。

主机发射都提前很多（kernel 在 GPU 上排队 70–220 µs），所以慢在 GPU 一侧，不是主机来不及发。msdKernel 发射得比 hydKernel 早，开始却晚了 30 µs，在 GPU 上排队 150 µs。

结论（依据就是上面的时间线）：
- 开了异步以后，关键路径变成了 MOLINK 链。nonbonded 在 171.5 结束，MOLINK 一直到 214.2 才结束。
- MOLINK 汇合前的那段被 nonbonded 和 PME 挤得从 27 拉长到 82 µs，所以重叠省下来的大部分又被抵消了。
- C2、C3 的 MOLINK 工作量小，被挤得少，所以能省 14–15 µs。

**未确认（Claude 推断）**：
- 给 MOLINK 的流设高优先级，让 GPU 先调度它（nonbonded 有约 40 µs 的余量），C5 也许还能省一部分。
- 怎么做：我们模块的分支流用 `cudaStreamCreateWithPriority` 设成最高优先级；molink 的侧流也要设，这得由 molink 加一个选项。
- 只改调度顺序，不改运算，结果应当逐位不变。没测。
- 时间线里所有 kernel 所在的流优先级都是 0；表里只有 stream 12、24 的优先级是 −5（最高），这一步没有 kernel 在它们上面跑。

### 流优先级试验（2026-11-24 20:2x–21:19，用户"可以 把需求丢给对面"；fulda 5090，开异步，nsys 3,000 步，每个数只跑一次）

- 模块 0.8.18 候选 v6（`build_v6`）：分支流用设备最高优先级建；181 上 10 个变体逐位相同（`run_bw181_v6.sh`）。
- molink 侧流高优先级选项（构建 `async-20261124T202508`，`setAsyncStreamHighPriority`）：bench 新增可选键 `molink_async_high_priority`。

wall/step 中位数，µs：

| | v5 + 侧流普通优先级 | v6 + 侧流普通优先级 | v5 + 侧流高优先级 | v6 + 侧流高优先级 |
|---|---|---|---|---|
| C3 | 192.8 | 192.7 | 192.6 | 192.3 |
| C5 | 216.6 | 216.7 | 216.7 | 216.6 |

（`run_fulda_prio2.sh`。前面一轮 `run_fulda_prio.sh` 用旧构建只开模块优先级，结果相同：C5 216.7 / 216.6，C3 194.1 / 192.7。）

**优先级没有效果。** 时间线（`nsys_prio2/tl_C5_v6_hp1.txt`）显示：
- 优先级确实生效了：s14、s15、s16 的优先级都是 −5（最高）。
- computeNonbonded 一次发 680 个块 × 256 线程，正好是 5090 的 170 个 SM 每个 4 块。它在 108 µs 开始后所有块同时驻留；优先级只影响排队中的块谁先上，不会抢占已经在跑的块。
- MOLINK 的分支只能用剩下的资源：pairShared 109.4、hyd 121.7、msd 141.7 开始，大约在 nonbonded 结束（168）时才跑完。
- 汇合后的串行尾巴（pairReduce → scatter，172 → 213；其中 geomBias 26 µs，单个块）是在 GPU 基本空闲时单独跑的。

**接下来能动的两处：**
1. 让 MOLINK 的分支在 nonbonded 驻留之前开始。gather 在约 92 µs 就结束了，而 bonded 是小块，占不满 GPU。
   - 之前侧流上模块前面有两次清零，把分支的开始推到了约 109 µs：molink 的私有力缓冲 1,168,128 B（molink 确认是他们的，正在去掉），我们的力缓冲 583,824 B。
   - 我们这边的改动是 v7（`build_v7`，0.8.18 候选）：力缓冲的清零挪到值 kernel 和分支都发射之后、geomBias 之前。181 上 10 个变体逐位相同（`run_bw181_v7.sh`）。这个核对每个构型只算一次力，跨步的顺序由之后的全量回归覆盖。
   - 等 molink 的新构建到了再测。
2. 汇合后的串行尾巴约 40 µs。geomBias 在逐位不变的前提下已经压不动了，再压要用户定。

### 去掉侧流上的清零（2026-11-24 21:2x–21:31；molink 构建 `async-20261124T204854`，私有力缓冲不再清零）

- fulda 5090，开异步，侧流普通优先级。`run_fulda_memset.sh`；v5 C3 第一次 nsys 起不来（"Failed to probe the process"），重跑一次，日志 `run_fulda_memset2.log`。
- 181 冒烟（`smoke_async181_v7.sh`）：新构建加 v7，C5 开、关异步，能量和力逐位相同。

wall/step 中位数，µs，每个数只跑一次：

| 层 | 202508 构建（有清零） | 204854 + v5 | 204854 + v7 |
|---|---|---|---|
| C3 | 192.8 | 188.7 | 190.3 |
| C5 | 216.6 | **205.0** | **203.0** |

- molink 去掉清零后，C5 少了 11.6 µs，C3 少了 4.1。v7 自己的那部分（C5 −2.0，C3 +1.6）在运行间差别以内。
- 和 0.8.16 同步相比：C5 270.0 → 203.0（−24.8%），C3 214.7 → 188.7–190.3（约 −11.5%）。
- C5 v7 的时间线（`nsys_memset/tl_C5_v7.txt`）：
  - 分支现在在 nonbonded（113.7）之前就开始了：hyd 99.7、pairShared 101.5、msd 103.6，约 140 µs 跑完。
  - 关键路径变成了汇合后的串行尾巴：pairReduce 152.5 → scatter 200.4。其中 geomBias 29.7 µs，在 174.7 之前和 nonbonded 重叠。
  - 汇合（约 140）到 pairReduce（152.5）之间有 12 µs 的空隙，还没查。

### v8：力缓冲清零放在 fork 之后（2026-11-24 21:3x–21:50）

- v7 的问题：清零被放到了分支发射之后，结果正好排在 pairReduce 前面，落在关键路径上。C5 中位数步里它在 143.2 → 150.8；全部步的中位数 3.5 µs，p90 12.8 µs。
- v8 改成：先在主流上记 fork 事件，分支流开始等这个事件，然后立刻在主流上清零，接着才是 pair / ss。
- 逐位：181 上 10 个变体全部逐位相同（`run_bw181_v8.sh`）。

fulda 5090，构建 `204854`，开异步，`run_fulda_v8.sh`，两轮，wall/step 中位数，µs：

| 层 | v5 | v8 |
|---|---|---|
| C3 | 188.1 / 189.1 | 188.5 / 188.6 |
| C5 | 205.1 / 204.7 | **201.6 / 201.8** |

- C5 两轮一致，少了 3.2 µs；C3 没有变化。和 0.8.16 同步相比，C5 270.0 → 201.7（−25.3%）。
- C5 v8 的时间线（`nsys_v8/tl_C5_v8.txt`）：
  - MOLINK 的分支在 nonbonded 开始（123.4）之前或前后就跑完了，pairReduce 139.4 结束。
  - 关键路径现在是 geomBias：148.9 → 189.0，40 µs。它单独跑时是 24 µs；这里只有一个块，和 nonbonded 抢同一批 SM 才变慢。后面接着 scatter。
- 剩下能压的主要就是 geomBias。逐位不变的余地已经用完，再压要接受舍入级变化，等用户定。

**v8 全量回归**（2026-11-24 21:56–22:20，fulda，用户"可以"）：`run_regress_v8.sh fulda`，`tests/molink` **208 passed**，rc 0，用时 23 分 52 秒（日志 `regress_v8_fulda.log`）。用的是同步的 molink 构建 np-20261110。三次回归的用时依次是 v3 6:47、v5 18:47、v8 23:52，为什么越来越慢不知道。

## 异步执行接进 api（2026-11-24 22:5x–23:1x，用户"做"）

- `run.molink_async`（`src/om_sampling/runtime/api.py`），默认关。
  - 打开时，在建 Context 之前对 job 里每个 MOLINKForce（path A、path B、composite 的各分量）调 `setAsyncExecution(True)`。
  - force_backend 是 torch 时拒绝；值不是 bool 也拒绝；molink 构建没有这个选项时报错，并指明要用哪个构建。
  - 和邻居表那两个键一样，记进 run.json，不进 identity。contract §7 已补。
- 测试 `tests/molink/test_molink_async.py`：
  - 181 上用异步构建 `async-20261124T204854`：3 passed。
    - q6 加邻居表加 NonbondedForce：开、关异步的 colvar 逐位相同；先开异步跑 200 步，再关掉续跑到 400 步，和一直同步跑的结果逐位相同。
    - composite 两个 OPES 分量：colvar 和两个分量的 kernel 都逐位相同。
    - 拒绝的情况按预期报错。
  - 用旧的 np-20261110 构建：两个异步测试按预期跳过；拒绝测试，以及原有的 api_nlist、composite 测试都通过（5 passed，2 skipped）。
- 正式作业要拿到异步的收益，`OM_ES_MOLINK_BUILD` 要指向 `async-20261124T204854/cuda`（或更新的构建），并且在 run 块里写 `molink_async: true`。

## geomBias（C5 开异步后的关键路径）（2026-11-24 23:0x 起；用户"1e-15  本质是 精度下线啊"，Claude 理解为允许舍入级差别）

### 分段计时

诊断副本 `geom_clock/ost_geom_bias_gclock.cu` = 0.8.18 加 clock64 探针，不是候选。fulda 5090，第 1000 次调用，线程 0 记的周期数。日志 `geom_clock/run_gclock.log`。

| 段 | C2 | C3 | C5 同步 | C5 异步 |
|---|---|---|---|---|
| 读坐标 | 1.4k | 2.2k | 1.5k | 1.5k |
| CV（warp 0 算值，warp 1 算 torsion 梯度） | 18.0k | 20.9k | 18.8k | 18.2k |
| combine 正向：行函数 + cvpath | 5.2k | 6.8k | **21.8k** | 21.9k |
| combine 正向：线程 0 求和 | 2.0k | 2.1k | 2.3k | 2.3k |
| 能量项（每项一个线程） | 2.8k | 3.5k | 2.8k | 3.2k |
| 线程 0 累加能量和 dE/ds | 6.3k | 6.9k | 7.7k | 7.7k |
| 反向：线程 0 链式法则 | 4.1k | 4.0k | 7.2k | 7.0k |
| 力 | 2.6k | 3.7k | 2.6k | 2.6k |
| 合计 | 47k | 55k | 70k（约 24 µs） | 70–80k |

- C5 有 29 个 CV、14 个 combine 行、29 个能量项、1 层。两个 cvpath 各 10 帧 × 5 个参数，分在两个 warp 上算。
- C5 比 C2 多出约 16k，基本都在 cvpath 上：每个 lane 依次对自己那一帧的 5 个参数做周期折返（一次 FP64 除法加 floor），梯度那遍又重新算一次。
- 每个 torsion 调 3 次 `vec`。开了 pbc 的话，每次 `vec` 里的 `mic` 要做 3 次前后依赖的 FP64 除法；warp 0 和 warp 1 各自都要算这些。

### v9（0.8.19 候选）：先做逐位不变的部分

- cvpath：每个（帧, 参数）的折返差只算一次，按 lane 分摊，存进 `cpc` 供第二遍原地使用。共享内存已经 43.6 KB，离静态上限 48 KB 不远，所以没有另开数组。
- dE/ds：每个 CV 一个线程，按项的原顺序累加；能量和放到 warp 1 的 lane 0 上同时算；弹簧、表格、PBMetaD 仍由线程 0 接着做。
- combine 的正向求和和反向链式法则：每个接收的 CV 一个线程，按行的原顺序累加。同一层里接收者不会是发送者，所以不会读到正在改的值。
- 181 上 10 个变体全部逐位相同，包括嵌套 combine（2 层）（`run_bw181_v9.sh`）。

v9 的 nsys 计时（fulda 5090，构建 `204854`，`run_fulda_v9.sh`，每个数只跑一次；geomBias µs/步 / 整步 wall/step 中位数 µs）：

| | v8 | v9 |
|---|---|---|
| C2 同步 | 18.5 / 200.2 | 17.7 / 199.3 |
| C3 同步 | 18.8 / 204.4 | 17.9 / 203.6 |
| C5 同步 | 24.5 / 221.2 | 21.7 / 219.1 |
| C5 异步 | 31.9 / 201.8 | **28.8 / 198.5** |

v9 之后 C5 geomBias 的细分（诊断副本 `geom_clock/ost_geom_bias_gclock9.cu`，第 1000 / 2000 次调用，周期数）：
- 读坐标 1.4–1.5k；
- CV 段：warp 0 18.5–19.2k，warp 1 13.2–13.8k；
- 行函数 4.0–5.6k；cvpath 每个 warp 11.4–12.9k；
- 其余（求和、能量项、能量、反向、写出、力）24.5–25.5k；
- 合计 62–64k（v8 是 70k）。

**未确认（Claude 推断）**：
- 每段都有 1–2k 周期的固定开销。可能的原因：`GeomParams` 是 kernel 参数，放在常量区，按 lane 不同的下标去读它（`cv_kind[c]`、`cv_u[c]`、`fa_off[k]` 等）时，常量缓存会按地址串行访问。没有测。
- warp 0 在 CV 段里不同种类的 CV 走不同分支，这些分支要串行执行：distance、torsion 的 atan2 链、直接取预算好的值。

**v9 全量回归**（fulda；脚本先等 GPU 空闲，23:27 起一直在等，02:45 才开跑，03:23 结束）：`tests/molink` **209 passed, 2 skipped**，rc 0，用时 37 分 42 秒（日志 `regress_v9_fulda.log`）。和之前 208 passed 的差别，来自新加的 `test_molink_async.py`：用 np-20261110 构建时，它的拒绝测试通过，2 个异步测试按预期跳过。跑的过程中 `src` 的 Python 代码改过（composite 冻结），不设冻结时行为不变。
