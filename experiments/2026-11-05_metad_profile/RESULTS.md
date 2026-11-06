# strict WT-MetaD 端到端剖析与提前优化（2026-11-05，181）

用户 2026-11-05："是的 还有 准备  搞 medad 性能 先看看代码提前优化一波"。目的：fulda（5090）空出来前，找出真实 MetaD 运行里积分之外的时间花在哪，能修的先修。

## 测的是什么

`profile_run.py`：真实 `api.Job` 运行，DHFR（23,558 原子），2D WT-MetaD on φ/ψ（残基 79），100×100 bin（101×101 周期表），pace = segment = 500，
strict，Sidecar `metad`，CUDA mixed，`checkpoint_every` 20 段；`force_backend` molink / torch；20,000 步 = 40 次更新；cProfile + `OM_ES_TIMING=1`。
181（2080 Ti，GPU 空闲，`env.txt`）。**2080 Ti 上的时间只用来找位置，不作性能结论。** 输出目录在项目 NFS 上（和真实运行一样）。

## 整体（`run_molink/profile_top.txt`、`run_torch/`）

| | MOLINK | TorchForce |
|---|---|---|
| run 墙钟 | 17.2 s | 35.3 s |
| 其中 `integrator.step` | 6.2 s | — |
| 2 次 checkpoint | 3.75 s（1.85 s / 次） | 同量级 |

## 每次更新（500 步）的关键路径，ms（`analyze_molink.log` / `analyze_torch.log`，后半段中位数；读数另测）

| 段 | MOLINK | TorchForce | 说明 |
|---|---|---|---|
| 边界读数 | ~2 | ~2 | `readout_breakdown.log`：getState 1.0 + 转 numpy 0.16 + float64 图（cuda）0.8；profile 里的 5 ms 含 getState 等前 500 步 GPU 跑完 |
| 等 RESULT | 4.9 | 4.1 | Sidecar on_sample 1.2、编码发送 2.1、IPC + 解码 0.6 … |
| 提交 | 5.7 | 6.2 | MOLINK：系数 2.6（已提速）+ 上传；TorchForce：OpenMM 内部样条 |

合计约 12–13 ms / 500 步。按 5090 上 φ/ψ MOLINK 每步 0.145 ms（`../2026-11-04_molink_vs_torch_5090/`）推，500 步约 72 ms，这部分约占 17 %（推断，5090 上没测）。

## 发现与处理

1. **checkpoint 每次 1.85 s（NFS）**：写 3.9 MB `.chk` + 0.3 MB `state.json`，关文件等 NFS 刷盘共 1.37 s；删旧 checkpoint 时对它调 `os.path.exists`（2 次共 1.30 s）。
   **修**：`SegmentRunner._checkpoint` 用同一函数里已有的 `os.listdir` 结果判断旧文件在不在，不再 stat（语义相同：清单在写完新文件之后取，只有本 runner 写这个目录）。
   复测（`run_molink_ckptfix/`）：checkpoint 0.62 s / 次，run 17.2 → 16.2 s（NFS 的数波动大）。回归 `tests/restart` + `tests/api`（含多 walker 保留两个 checkpoint）：**23 passed**（`tests/_out/restart_api_2026-11-05_ckpt_listing.log`）。
   剩下的是写文件本身（NFS 带宽）；`checkpoint_every` 20 段 = 每 10,000 步一次，5090 上 10,000 步约 1.5 s，checkpoint 和它同量级 → **checkpoint 频率对端到端影响很大**。后台线程写 checkpoint 能藏住它，但改的是核心续跑路径，**没做，要用户定**。
2. **读数**：改 CPU 能省约 0.4 ms，但和 cuda 差 1 ulp（2.2e-16 rad），hill 中心不再逐位复现，**不改**。
3. **Sidecar MetaD 方法**：离线 add_hill 0.17 + WT 高度 0.03 + table_values 0.16 ms，`np.add.at` 0.004 ms，没有可改的；运行中的 on_sample 1.2 ms、编码 2.1 ms 比离线慢 3–5 倍（11-02 起一直有，猜是两次更新间 CPU 空闲降频，未核实）。
4. 提交：MOLINK 的系数今天已 4.5 → 2.6 ms（`../2026-11-05_spline_mt/`）；剩下的列表转换约 0.3 ms，不值得改。

## 为 fulda 准备的（等用户说 fulda 空了再跑）

`run_fulda_e2e.sh`：同一个 `profile_run.py`，molink / torch × `checkpoint_every` 20 / 1000，各 100,000 步（200 次更新），结果到 `runs/<时间>/`。
181 上的这次运行就是它的冒烟。另有 `../2026-11-04_molink_vs_torch_5090/run_fulda_pathb.sh`（每步开销与换表的同进程对照）。

## fulda（RTX 5090）结果（2026-11-06 01:43–01:48；用户："fulda 上跑完了。。。 你有什么要测试的跑一波"）

`run_fulda_all.sh`（PID 4126841，`pids_fulda.txt`），开始时 fulda load 0.08、GPU 0 %、2 MiB；结束后无残留进程。输出 `runs/20261106T014357/`
（`env.txt`、`<backend>_ck<N>/profile_top.txt`、`*.timing.log`）。DHFR，2D WT-MetaD φ/ψ，101×101 表，pace 500，strict，CUDA mixed，100,000 步 = 200 次更新，各跑一次。
同时跑的同进程对照见 `../2026-11-04_molink_vs_torch_5090/RESULTS.md` 末节（base 0.1416 ms/步）。

**稳态（积分循环 = `_advance` + `_boundary` 的累计时间 / 步数；不含启动、关闭、checkpoint）**，`checkpoint_every` 1000 那两次：

| | ms/步 | ns/day（2 fs） | 相对无 bias（base 0.1416，1220 ns/day） |
|---|---|---|---|
| **MOLINK MetaD** | **0.1594** | **1084** | 慢 12.6 %（力 +0.0074 ms/步，其余是每 500 步一次的读数 / 等 Sidecar / 换表，约 5 ms / 次） |
| TorchForce MetaD | 0.6403 | 270 | 慢 4.5 倍 |

MOLINK / TorchForce = 4.0 倍（整步）。

**每次更新的关键路径（ms，后半段中位数，`*.timing.log`）**：MOLINK 等 RESULT 1.03 + 换表 1.42；TorchForce 0.70 + 1.86。181 上是 4.9 + 5.7（宿主 CPU 慢，`run_molink/`）。

**checkpoint（`checkpoint_every` 20 = 每 10,000 步）**：MOLINK 每次 1.07 s，TorchForce 0.85 s（fulda 经网络写 NFS；含今天的 listdir 修复）。
算进去以后 MOLINK 0.266 ms/步（650 ns/day），**比不算 checkpoint 慢 40 %**；TorchForce 0.725 ms/步。→ 后台写 checkpoint（`docs/design_async_checkpoint.md`）在 5090 上收益很大。

**局限**：一个体系、一个最便宜的 CV（φ/ψ）、一次运行；输出在 NFS；MOLINK 用 sm_75 + PTX 的构建在 5090 上 JIT；没有 openmm-plumed 的 MetaD 对照（只有 φ/ψ umbrella 的）；
固定开销（启动约 1.2–1.6 s、Sidecar 关闭约 1.4 s、minimize）没算进稳态，长运行里摊薄。

## 和 openmm-plumed 比 MetaD（fulda，RTX 5090，2026-11-06 02:06–02:17；用户："fulda 空的 你 看看 fulda 上对比我们的和openmm-plumed 性能差别"）

`run_fulda_vs_plumed.sh`（PID 4130150）→ `runs/20261106T020617_vs_plumed/`。开始时 fulda load 0.13、GPU 0 %。PLUMED = experiments/2026-10-30_openmm_plumed 的可移植构建
（PlumedForce），**真实 WT-MetaD 在 PLUMED 里跑**：TORSION ×2 + `METAD SIGMA=0.35,0.35 HEIGHT=1.2 PACE=500 BIASFACTOR=6 TEMP=300 GRID 100×100`（PLUMED 默认样条），
参数与我们的 MetaD 相同；每次 100,000 步沉积 202 个 hill（HILLS 文件）。PLUMED 线程 1 / 8 各一组。

**1. 同进程配对的每步额外开销（compare.py，10 轮 × 2000 步，比 base 0.1416 多，ms/步，95 % 区间）**

| | PLUMED 1 线程 | PLUMED 8 线程 |
|---|---|---|
| **PLUMED MetaD（真实沉积）** | **+0.170** [0.164, 0.209] | **+0.164** [0.151, 0.172] |
| PLUMED φ/ψ umbrella | +0.173 | +0.162 |
| **MOLINK 路径 B（表格力）** | **+0.0084** | **+0.0085** |
| TorchForce 路径 B | +0.483 | +0.483 |
| 原生 CustomCVForce 路径 B | +0.0175 | +0.0184 |

（我们的路径 B 这里是固定表；表的更新由 Sidecar 每 500 步做一次，摊到每步的代价在下面的端到端里。）

**2. 端到端 MetaD 吞吐（ns/day，2 fs）**

| | ms/步 | ns/day | 相对无 bias 1220 |
|---|---|---|---|
| **MOLINK MetaD（strict + Sidecar，稳态，01:44 那次）** | 0.159 | **1084** | −11 % |
| PLUMED MetaD 8 线程（`plumed_e2e.py`，与 base 交替） | 0.299 | 577 | −53 % |
| PLUMED MetaD 1 线程 | 0.312 | 555 | −55 % |
| TorchForce MetaD（strict + Sidecar，稳态，01:44 那次） | 0.640 | 270 | −78 % |

读法：**MOLINK MetaD 比 openmm-PLUMED 快约 1.9 倍（整步）**；bias 带来的每步额外开销（端到端 − base）MOLINK 约 0.018 ms，PLUMED 约 0.16–0.17 ms，约 9 倍。
TorchForce 路径 B 比 PLUMED 慢约 2 倍（插件底价 + 每个 CV 一个 TorchForce）。PLUMED 1 → 8 线程只快 4 %（开销在每步搬坐标 / 力和同步，不在 CV 计算；推断，没拆）。

**我们那几组为什么用 01:44 那次**：这次批处理里的 `ours_*`（02:12–02:17）和 181 上 01:56–02:16 的完整回归重叠，回归在大量读写 NFS；这几组的 minimize、Sidecar 关闭、colvar 追加都明显变慢
（例：torch ck1000 run 71 → 100 s，minimize 1 → 11 s），**作废**。另外开了后台写 checkpoint 之后 cProfile 只看主线程，累计时间不可信，以后端到端只看墙钟。
教训：测性能时 181 上不跑大回归（memory 里 NFS 那条）。

**局限**：一个体系、φ/ψ（最便宜的 CV）；我们和 PLUMED 的端到端不是同一个进程交替测的（各自和自己的 base 比：PLUMED 那次 base 1220.7 / 1218.4，我们那次 compare 的 base 0.1416 ms，一致）；
PLUMED 每步一次 CPU 往返，CV 越重它的 CPU 部分越重，这里没测重 CV。

## V5：后台写 checkpoint 在 5090 上（fulda，2026-11-06 02:26–02:32，干净重测）

`run_fulda_v5.sh`（PID 4133578）→ `runs/20261106T022558_v5/`。开始时 fulda load 0.00、GPU 0 %；**181 上同时没有任何任务**。`profile_run.py ... noprofile`
（不开 cProfile），DHFR strict WT-MetaD，100,000 步，`checkpoint_every` 20（= 10 次 checkpoint）；量是整个 `job.run` 的墙钟 run_s（含启动、关闭等固定开销）。
顺序交替：molink async → sync → torch async → sync → molink sync → async → molink ck1000 async。

| | 后台写（async） | 同步写（sync） |
|---|---|---|
| MOLINK ck20 | 33.59 s（批次第 1 个）、**22.87 s** | 31.34、33.20 s |
| TorchForce ck20 | **70.07 s** | 77.94 s |
| 参照：MOLINK ck1000（1 次 checkpoint） | 22.34 s | — |

读法：
- **MOLINK：后台写时 checkpoint 每 20 段一次（22.87 s）和几乎不写（22.34 s）只差 0.5 s；同步写是 31–33 s。** 10 次 checkpoint 的代价约 9–10 s → 约 0.5 s，基本藏住了。
- TorchForce：77.9 → 70.1 s，省下 7.9 s（约 0.8 s × 10 次，与 01:44 剖析里每次 0.85 s 一致）。
- 批次第 1 个（molink async 33.59 s）是例外：它的 Sidecar 等待 2.01 s（其余 0.61–0.94 s），01:44 那批的第 1 个（molink ck20 sync 34.3 s）也偏慢。猜是冷启动（PTX / kernel 编译缓存），**没核实**；只跑了一次，所以 async 的结论靠第 2 次（22.87 s）加 TorchForce 那组，样本少。
- 端到端换算：MOLINK MetaD 在 checkpoint 每 20 段时，从 01:44 的约 650 ns/day（同步写）回到和不写 checkpoint 基本相同的水平（约 1080 ns/day，按 run_s 差推，不是稳态循环单独计时）。

## 重复测量：端到端 MetaD × 5（fulda，RTX 5090，2026-11-07 10:16–10:29；用户："继续做性能测试" → "跑"）

`run_fulda_rep.sh`（PID 75888 / 75889，`pids_fulda.txt`）→ `runs/20261107_rep/`；汇总 `analyze_rep.py` → `runs/20261107_rep/summary.json`。
开始时 fulda load 0.00、GPU 0 %、2 MiB；181 上没有我的任务。5 轮，每轮三种配置各一次、顺序轮换（M T P / T P M / P M T）：
我们的 MOLINK、TorchForce（strict + Sidecar，DHFR φ/ψ 101×101，pace 500，**checkpoint_every 20 + 后台写**（生产默认），100,000 步，noprofile）；
openmm-plumed 8 线程（`plumed_e2e.py`，同进程 base / PLUMED MetaD 交替 10 × 10,000 步）。15 次全部 exit 0，跑完 fulda 无残留进程。

两个量分开报，不混比：
- **循环**（ms/步）：我们 = `md_timing.jsonl` 第一个到最后一个段边界的墙钟 / 步数，**含** Sidecar 等待、换表、每 10,000 步一次的后台 checkpoint，不含启动 / minimize / 关闭；
  PLUMED = `plumed_e2e` 的 step(500) 循环中位数（无 checkpoint）。这两个是同一种量。
- **整次运行**（`run_s` / 100,000 步）：只有我们有（`plumed_e2e` 不计 setup）。

| 循环 | 中位 ms/步 [5 次最小, 最大] | ns/day（2 fs） | 比 base 多 |
|---|---|---|---|
| base（无 bias，PLUMED 进程里交替测） | 0.1416 [0.1416, 0.1418] | 1220 | — |
| **MOLINK MetaD** | **0.1573** [0.1569, 0.1577] | **1098** | +0.016 |
| PLUMED MetaD 8 线程 | 0.2986 [0.2967, 0.3008] | 579 | +0.157 |
| TorchForce MetaD | 0.6305 [0.6300, 0.6336] | 274 | +0.489 |

- **MOLINK / PLUMED = 1.90 倍（循环，含 checkpoint）**；bias 带来的每步额外开销约 10 倍差（0.016 vs 0.157）。5 次之间的离散 < 0.6 %，和 11-06 的单次结果（1084 / 577 / 270）一致。
- 我们的循环里已经含后台 checkpoint（每 10,000 步），所以"约 1080 ns/day"现在是直接测的循环吞吐（1098），不再是按 run_s 差推的。

| 整次运行（100,000 步 = 0.2 ns） | run_s 中位 [最小, 最大] | 整次 ns/day 中位 | 固定开销 = run_s − 循环（s） |
|---|---|---|---|
| MOLINK | 20.58 [20.07, 29.60] | 840 | 4.3–4.8（3 次），12.8、13.9（r2、r1） |
| TorchForce | 68.63 [68.22, 80.91] | 252 | 5.2–5.9（4 次），17.9（r2） |

- 固定开销正常时约 4.5 s（MOLINK）/ 5.3 s（TorchForce）；其中 `step 100000` 到 Sidecar 关闭约 2 s，其余在循环开始前（建 Context、minimize、写 identity / run.json 等）。
  0.2 ns 的短运行里它占 MOLINK 整次时间的约 1/4；生产长度（例如 100 ns）里可忽略。
- **3 次异常（+8–13 s）全在循环开始之前**（由 run_s 起点到日志 "metad mtd" 一行的间隔：异常 9.5–14 s，正常约 2 s），循环本身不受影响。
  出现在 r1 molink（批次第 1 个）、r2 torch、r2 molink；r3–r5 没有。所以 11-06 "批次第 1 个偏慢 = 冷启动"的猜测不充分（r2 也有）。
  原因没有定位：循环开始前没有分段计时，是 Context / kernel 编译、minimize 还是 NFS 写，**不知道**。

### 循环前 +8–13 s 的分段计时（fulda，2026-11-07 10:49–10:55；用户："可以 看一眼"）：**没有复现**

`prestart_timing.py`（monkeypatch，不改 `src/`；181 冒烟 `smoke_prestart_181/`）+ `run_fulda_prestart.sh`（PID 80407 / 80408）→ `runs/20261107_prestart/`。
同样的 M T P 轮换，8 轮；我们的每次 20,000 步，PLUMED 3 × 5,000 步只当邻居。24 次全部 exit 0。
16 次我们的运行，`job.run` 进入到第一个段边界：MOLINK 1.31–2.41 s，TorchForce 2.13–2.79 s，**没有一次出现 +8 s 以上**。各段（s，典型值）：

| | path A | path B | Context | minimize | SidecarRunner 初始化 | run.json | runner.run → 第一个边界（Sidecar 启动 + 前 500 步） |
|---|---|---|---|---|---|---|---|
| MOLINK | 0.13 | 0.005 | 0.08 | 0.16 | 0.01 | 0.015 | 0.8–1.9 |
| TorchForce | 0.13 | 0.037 | 0.17 | 0.9–1.3 | 0.01 | 0.015 | 0.7–1.3 |

- 结论：20261107_rep 那 3 次异常没有复现，**原因仍然不知道**。可能和那批的条件有关（100,000 步的长运行、那段时间 NFS 上别人的负载），都没有验证。
  从 rep 的日志只能确定异常落在 "metad mtd" 一行之前，即上表前六段之一（它们正常时合计 < 1.5 s）。以后若要再查，长运行里一直带着 `prestart_timing.py` 跑即可。
- 顺带看到：TorchForce 的 minimize 约 1 s，MOLINK 0.16 s（minimize 的每次力计算也要付 TorchForce 底价；推断）。
