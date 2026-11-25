# PTP1B 真实作业：MOLINK 同步 vs 异步（2026-11-25，fulda RTX 5090）

用户 2026-11-25："好的 跑"（计划表在对话里）。
- 作业：和 11-22 完整作业同一份配置（`../2026-11-22_bench_ptp1b_v2/job_molink.yaml`，fulda 本地副本）。
  - 内容：C3 层 CV + 冻结谐振子 + OPES_METAD(dwpd, rwpd)，pace 500，`cv_sharing` 开（静态项和 OPES 表合在一个 MOLINKForce 里）；
  - 参数：`segment_steps` 500，checkpoint 每 20 段，mixed 精度。
  - 两份配置只差 `run.molink_async: false / true`（`job_sync.yaml` / `job_async.yaml`）。
- 构建：molink `async-20261124T204854`，模块 `build/molink` = 0.8.19。
- 方式：同步、异步交替，3 轮；每轮跑 5,000 步和 55,000 步。输入输出都在 fulda 本地盘。
  - 计时脚本 `job_timed.py` 分别记录 import、`Job.from_config`、`Job.run()`（建 Context、Sidecar、积分循环、换表、checkpoint、收尾）的时间。
  - 运行脚本 `run_pair.sh`，结果 `timings.txt`。
- 10:43:38 开跑，10:46:22 结束。

## 积分循环吞吐（runner 日志的 steps/s）

这个数是从循环开始算起的累计平均，包括每段边界的读数、换表（每 500 步一次）和 checkpoint（每 10,000 步一次）。取 55,000 步那组：

| | r1 | r2 | r3 | 中位数 | µs/步 |
|---|---|---|---|---|---|
| 同步 | 3802 | 3797 | 3803 | 3802 | 263.0 |
| 异步 | 4113 | 4116 | 4121 | 4116 | 243.0 |

异步吞吐高 **8.3%**，每步少 **20.0 µs**。三轮之间最多差 0.2%。

## 完整 `Job.run()` 时间（s）

| | 5,000 步 r1 / r2 / r3 | 55,000 步 r1 / r2 / r3 |
|---|---|---|
| 同步 | 16.07* / 5.39 / 4.55 | 20.92* / 17.54 / 17.69 |
| 异步 | 4.47 / 4.46 / 5.27 | 16.43 / 16.41 / 16.44 |

- \* 同步 r1 是本次第一个用到 GPU 的作业。它的 5,000 步 `run()` 比其余几次多了约 11 s，55,000 步那次也偏慢，推测是冷启动（CUDA kernel 首次加载）。另外两轮相互一致，下面不算 r1。
- 55,000 步：同步 17.54 / 17.69 s → 异步 16.41–16.44 s，完整 `run()` **少约 6.7%**（约 1.2 s）。
- 固定开销（`run()` 减去按吞吐算的循环时间，主要是建 Context、起 Sidecar、收尾）：两种模式都是约 3.1 s。5,000 步那组的 `run()` 在 4.5–5.4 s 之间波动，所以不用它和 55,000 步相减来求每步时间。
- `Job.from_config` 0.9–1.4 s；import 约 0.06 s（第一次 0.43 s）。

## 和以前的数比

- 11-22 同一份作业：MOLINK 0.8.15、同步，约 0.29 ms/步（`../2026-11-22_bench_ptp1b_v2/RESULTS.md` §2，按日志时间戳算，±8%）。现在 0.8.19 同步是 0.263 ms/步，开异步后 0.243 ms/步。
- 同一张卡上纯 OpenMM 是 0.209 ms/步（11-22 1120-04 基准）。所以开异步后，这个作业在纯 MD 之上多出约 34 µs/步（+16%）。这是两次分开测的数，不是同一次运行里的配对。

## composite 作业 + 和 PLUMED 比（2026-11-25 11:00–11:05，用户"可以 然乎 整体最后再和 plumed  对一遍看看速度啊？"）

脚本 `run_composite_plumed.sh`，PLUMED 那边的作业脚本 `plumed_job.py`，结果 `timings_composite_plumed.txt`。

composite 作业用 11-23 冒烟的配置（`composite_closed.yaml` 换成 fulda 本地的体系路径，即 `comp_sync.yaml` / `comp_async.yaml`）：
- 偏置：OPES(dwpd, rwpd) pace 500、OPES(spdfg) pace 1000、dwpd 上墙。
- CV：distance、rmsd、8 个 torsion、12 个 trig、2 个 cvpath。和 C3 作业相比，没有 contacts / coordination，多了 cvpath。
- MOLINK 上是 3 个 MOLINKForce：墙一个，两张表各一个。composite 不做 S1 合并。

### MOLINK 同步 vs 异步（55,000 步，3 轮交替）

| | 吞吐 r1 / r2 / r3（步/s） | 中位数 | µs/步 | `Job.run()` r1 / r2 / r3（s） |
|---|---|---|---|---|
| 同步 | 3242 / 3255 / 3259 | 3255 | 307.2 | 22.62* / 19.55 / 19.54 |
| 异步 | 3652 / 3666 / 3669 | 3666 | 272.8 | 17.70 / 18.55 / 17.66 |

- 异步吞吐高 **12.6%**，每步少 **34.4 µs**；`Job.run()` 19.55 → 17.70 s（**−9.5%**）。
- \* 同步 r1 是这一批里第一个作业，偏慢，推测是冷启动。

### PLUMED（openmm-plumed，plumed_all 构建，55,000 步，各跑一次）

| 作业 | PLUMED 线程 1 | PLUMED 线程 8 | MOLINK 同步 | MOLINK 异步 | 异步 MOLINK 快多少 |
|---|---|---|---|---|---|
| C3 + OPES | 1412 步/s（708 µs/步） | 1287 | 3802 | 4116（243.0 µs/步） | **2.92×**（同步 2.69×） |
| composite | 2114 步/s（473 µs/步） | 1967 | 3255 | 3666（272.8 µs/步） | **1.73×**（同步 1.54×） |

- PLUMED 开 8 线程反而比 1 线程慢。11-22 测的 PLUMED C3 + OPES 是 0.714 ms/步，和今天的 708 µs 一致。
- 两边量的不是完全同一个东西：PLUMED 是积分循环本身（每 10,000 步一次 checkpoint，每 500 步 PRINT，每 10,000 步写 STATE），不含建体系；MOLINK 是 runner 循环的累计吞吐（每 500 步一个边界：读数、Sidecar 样本、换表，checkpoint 每 10,000 步）。

### 未确认（Claude 推断）

- composite 作业的 CV 比 C3 少（没有成百对的 contacts / coordination），MOLINK 却比 C3 作业慢 44 µs/步（同步 307 vs 263）。推测主要是多个 MOLINKForce 各自付的固定开销（每个 Force 一次 gather / 模块 / scatter），加上 CV 重复计算（dwpd 在墙和 op 表里各算一次；cvpath 的参数只在 os 表里算）。没有看 nsys 时间线，没核实。
- PLUMED 跑 composite 比跑 C3 快，因为它没有成百对的 contacts / coordination，两张 OPES 表的开销在 PLUMED 里不大。所以 composite 上 MOLINK 的倍数小，主要是 MOLINK 一侧多张表的开销造成的（推断）。

## composite 的额外开销在哪（nsys，2026-11-25 11:10–11:12，用户"可以"）

`run_nsys_jobs.sh`：4 个完整作业各跑 11,000 步，分析时跳过前 1,000 步。分析脚本 `job_steps.py`、`step_diff.py`、`tail_steps.py`（只读 sqlite），输出在 `nsys_jobs/`。

**每步平均耗时**（µs）和吞吐一致：

| | 平均 | 普通步（中位数） | 每 3–4 步一次的邻居表长步摊到每步 | 超过 1 ms 的步摊到每步 |
|---|---|---|---|---|
| C3 作业，同步 | 261.6 | 207.2 | 约 27 | 28.4 |
| C3 作业，异步 | 241.3 | 189.6 | 约 25 | 28.1 |
| composite，同步 | 304.2 | 229.5 | 约 27 | 48.6 |
| composite，异步 | 282.7 | 244.1* | — | 48.6 |

- 第三、四列是从 `job_steps.txt`、`tail_steps.txt` 拆出来的近似值；四列不严格相加。
- \* composite 异步的普通步分布有两个峰（p10 189.8，中位数 244.1），没有细查。

1. **邻居表长步**：约 30% 的步（每 3–4 步一次）里，`findBlocksWithInteractions` 从 0.6 µs 涨到 101 µs。这是 OpenMM 自己重建邻居表，每个作业都有，和 MOLINK 无关。
2. **每个 MOLINKForce 的固定开销**（composite 同步，中位数步）：3 条 MOLINK 链依次跑，
   - 墙那条：3 个 kernel，跨 17.8 µs；
   - op 表：6 个 kernel，跨 34.7 µs；
   - os 表：3 个 kernel，跨 20.5 µs；
   - C3 作业只有 1 条链，跨 58 µs。

   每步的累计时间：gather 13.2 vs 6.3 µs，geomBias 29.9（3 × 10.0）vs 21.4 µs，scatter 3 次共 5.8 µs，另有 3 次力缓冲清零，每次 0.6–1.1 µs。composite 的普通步和邻居表长步都比 C3 作业多约 22 µs（229.5 vs 207.2；318.8 vs 296.3）。
3. **边界开销**：
   - 每 10,000 步有 79 个超过 1 ms 的步，间隔中位数 125 步，也就是每个 500 步的段边界大约 4 个；其中 19 个里有 torch kernel，即每个边界一次 CV 读数。
   - 这些长步平均：C3 作业 3.8 ms，composite 6.4 ms。摊到每步：C3 28.4 µs，composite 48.6 µs；同步、异步一样。
   - composite 多出的约 20 µs/步在这里（两张表、读数更多）。读数、换表、Sidecar 往返各占多少，没有拆。

**小结**：composite 比 C3 作业多约 43 µs/步，约一半（22 µs）是多出的两个 MOLINKForce 的固定开销，约一半（20 µs）是边界开销。另外，即使只有一张表的 C3 作业，边界开销也有 28 µs/步，约占每步 12%；它和 MOLINKForce 个数无关，是另一个值得压的地方。

### 未确认（Claude 推断）

- 边界长步里的 torch kernel，推测是 `_BiasReadout` 用 TorchScript 在 GPU 上重算 CV。模块的 geomBiasKernel 本来就会把 CV 值写进 `cv_out`，如果读数改成直接取模块的 CV，有可能省掉其中一大块。没有核实读数路径，也没测。
- 每个边界约 4 个长步，其余 3 个可能是 Sidecar 往返、换表（setTableValues）和 checkpoint 摊下来的，没拆。
