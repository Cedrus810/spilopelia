# V6 计划表：解析双阱上 WT-MetaD 的 FES 与精确解对照（2026-10-19；用户 19:2x 说"跑"，在 183 上跑 32 个副本）

来源：`docs/design_nonperiodic_tables.md` §6 V6；`docs/STATUS.md` 待办 1。这是 WT-MetaD 第一次在 FES 层面检查。

## 要回答的问题

在有精确解的体系上，路径 B 的 WT-MetaD（strict Sidecar，非周期表）算出的 FES，是否在统计误差内等于精确的 F(x) = U_x(x) + C？

## 体系与参数

| 项 | 值 | 说明 |
|---|---|---|
| 体系 | `DoubleWell2D(barrier=20)`：1 个粒子（1 Da），y、z 被约束；另有 2 个固定锚点 | CV 是精确的 x（两段距离经 COMBINE），F_x = U_x 精确成立 |
| **势垒** | **20 kJ/mol（8 kT）** | **与模型默认不同：默认是 8 kJ/mol（3.2 kT）。冒烟时普通 MD 在 40 ps 内就来回越过 5 次，用它测 MetaD 区分度不够；20 kJ/mol 时第一次越过发生在 22.5 ps，也就是 bias 填起来之后** |
| MetaD | σ 0.05 nm，h 1.0 kJ/mol，pace 500 步（1 ps），γ 8，T 300 K，网格 [−1.2, 1.2]/96 | U_x(±1.2) = 453 kJ/mol，CV 不会碰到网格边上的两个格子（contract §5） |
| 积分 | LangevinMiddle，300 K，摩擦 5/ps，dt 2 fs，Reference（double） | 每个副本单线程 |
| 规模 | 16 个副本 × 4×10⁶ 步（8 ns、8000 个 hill），副本之间只有随机种子不同 | 用 16 个副本之间的离散程度估计误差 |
| checkpoint | 每 200 000 步一次 | state.json 会随 hill 数增大（8000 个 hill 约 1 MB），所以写的频率不能太高，以减轻 NFS 负担；总共约 20 次 × 16 个副本 |

## 运行（用户改为在 183 上跑，32 个副本；下表原为 181 版，以本段为准）

- 节点 183（`korakuen@192.168.0.183`，19:15 时 load 0.01，40 核 / 80 线程，可用内存 87 GB），直接用 NFS 上的项目目录和 `openmm_dev`。
- 183 上冒烟：10 万步 35.0 s，约 3000 步/秒（`smoke_183.log`）。
- 32 个副本 × 4×10⁶ 步，预计 25–35 分钟；PID 记在 `pids.txt`（每行：副本号、PID）。
- 19:17:13 启动。19:19 核对：32 个副本都写出了 step 200000 的 checkpoint，colvar 在增长；并行时每个副本约
  1800–2000 步/秒（单独跑时约 3000），预计 19:52–19:55 结束。
- 分析区域改为 U ≤ 30 kJ/mol（12 kT）。原来写的 6 kT 会把 20 kJ/mol 的势垒排除在外。脚本：`v6_analyze.py`。

原 181 版：

| 项 | 内容 |
|---|---|
| 命令 | `for k in $(seq 0 15); do OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src setsid nohup python experiments/2026-10-19_wtmetad_fes/v6_run.py --replica $k --steps 4000000 > experiments/2026-10-19_wtmetad_fes/runs/r$k.log 2>&1 < /dev/null & echo $! >> experiments/2026-10-19_wtmetad_fes/pids.txt; done`（`v6_run.py` 里的 CK 先改成 800 段） |
| 节点 | 181（本机） |
| 核数 / GPU | 16 个 MD 进程，各 1 线程；另有 16 个 Sidecar 进程（numpy，大部分时间空闲）；不用 GPU |
| 当前负载（18:47） | load 6.1 / 80 线程；同一用户有另外 6 个 python 进程各占 1 核；内存可用 63 GB；GPU 空闲 |
| 预计耗时 | 冒烟实测单副本约 2800 步/秒（10 万步 35.9 s，含启动）→ 4×10⁶ 步约 24 分钟。16 个并行，核数够，估计 25–35 分钟（NFS 写入可能拖慢，没实测） |
| 可续跑 | 可以：同一条命令从最近的 checkpoint 接着跑，最多损失 20 万步（约 70 s） |
| 输出 | `experiments/2026-10-19_wtmetad_fes/runs/r<k>/`（colvar、hills.jsonl、state.json），每个副本约 3 MB |
| 杀进程 | 只按 `pids.txt` 里的 PID 杀，杀之前先用 `ps -o pid,etime,cmd -p` 核对 |

## 分析（跑完以后做，几分钟；脚本到时再写）

1. **E1，bias 估计：** F̂(x) = −γ/(γ−1)·V(x, t)。V 用 hill 列表按 PLUMED kernel 直接求和得到，不经过表插值。分别取 t = 2、4、8 ns。
   **已知的系统偏差：** σ 有限会把 F 抹平，量级约为 σ²/2 · F''，在井底 F'' = 8B/a² = 640 kJ/mol/nm²，对应约 0.8 kJ/mol。
   所以 E1 在井底不可能和精确解完全一致；我会把这项预期偏差和结果一起列出来，不把它当成 bug。
2. **E2，重加权估计（主检查）：** 用 Tiwary–Parrinello 的 c(t) 给每帧加权，F(x) = −kT ln Σ w δ(x − x_t)，w = exp(β(V(x_t, t) − c(t)))。
   这个估计不受 σ 抹平的影响。样本取 colvar 的每一行（每 250 步一行），丢掉前 1 ns 作为平衡期。
3. **怎么和精确解比：** 只比较 U_x ≤ 6 kT 的区域（|x| ≲ 0.68 nm）。常数 C 用加权平均对齐。逐点用 16 个副本的标准误 SE
   算 z = (均值 − 精确值)/SE，报告 RMSE、最大 |z|，以及井底和势垒处的值。
4. **检测力（不预设通过线）：** 把能检测出的最小偏差（3·SE）和"势垒错 1 kJ/mol"（拿 barrier = 19 的精确解来比）放在一起报告，
   说明这次检查能分辨到什么程度。**不设通过 / 不通过的门**（全局规则 §8）：数字交给你判断。

## 不做

- 不在 GPU 上跑（体系太小，这里看不出 GPU 和 CPU 的差别；这一步只看正确性）。
- 不跑多 walker / async 版本（如有需要，另报计划）。
