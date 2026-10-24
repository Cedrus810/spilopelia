# O-V4 计划表：解析双阱上 OPES_METAD 的 FES 与精确解对照（2026-10-20；用户 13:3x 说"丢给183……同意"，已启动）

来源：`docs/design_opes.md` §4 O-V4（P4：FES 检查是长任务，先报计划）。做法和 V6（`experiments/2026-10-19_wtmetad_fes/`）一样，只把 bias 换成 OPES。

## 要回答的问题

1. 在有精确解的体系上，路径 B 的 OPES（strict Sidecar，非周期表）重加权得到的 FES，是否在统计误差内等于精确的 F(x)？
2. O-V2 发现的差异（MD 端的力是 V 的样条，在没探索过的尾部和 PLUMED 的力差到力的量级）在 FES 层面能不能看出来？

## 体系与参数

| 项 | 值 | 说明 |
|---|---|---|
| 体系 | 和 V6 完全相同：`DoubleWell2D(barrier=20)`（8 kT），CV 是精确的 x，Reference 平台，LangevinMiddle 300 K、摩擦 5/ps、dt 2 fs | |
| OPES | σ 0.05 nm（固定初始宽度，随 N_eff 收窄），**BARRIER 30 kJ/mol**，γ 用默认值 BARRIER/kT = 12.0，pace 500 步（1 ps），网格 [−1.2, 1.2]/96，其余参数都用 PLUMED 默认 | BARRIER 取 30 是为了覆盖 20 kJ/mol 的井间势垒和分析区 U ≤ 30。设计稿没有规定这个值，**你如果有偏好请说** |
| 规模 | 32 个副本 × 4×10⁶ 步（8 ns，每个副本沉积 8000 个 kernel），副本之间只有随机种子不同（与 V6 相同） | 用副本之间的离散程度估计误差，分辨率可以和 V6 直接比 |
| checkpoint | 每 20 万步一次 | |

## 冒烟（已做，181，`smoke.log`、`smoke/`）

- 单个副本 20 万步用时 66.7 s，约 3100 步/秒（含启动）。
- x 覆盖 −0.75 … 0.75；第一次越过势垒在 3.5 ps；后 200 ps 里来回 76 次。
- 400 个 kernel 压缩后剩 34 个；`state.json` 12 kB。

## 运行

**启动记录：** 13:38:42（183 本机时间）用 `launch_183.sh` 启动了 32 个副本，PID 记在 `pids.txt`。torch 的 import 很慢，13:42:09 开始积分。13:42:22–13:42:34 核对：32 个 PID 都活着，colvar 从 111 行增长到 247 行，约 2800 步/秒，预计 14:10–14:20 跑完。BARRIER 30 由用户随计划一起认可。分析脚本 `o_v4_analyze.py` 已经在冒烟输出上试过，重放和 Sidecar 状态逐位一致。

| 项 | 内容 |
|---|---|
| 命令 | 在 183 上：`for k in $(seq 0 31); do OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src setsid nohup <openmm_dev python> experiments/2026-10-20_opes_fes/o_v4_run.py --replica $k --steps 4000000 > experiments/2026-10-20_opes_fes/runs/r$k.log 2>&1 < /dev/null & echo "$k $!" >> experiments/2026-10-20_opes_fes/pids.txt; done`（用 `bash -c` 包起来，`set -euo pipefail`） |
| 节点 | 183（13:34 时 load 0.00，40 核 / 80 线程，可用内存 87 GB）。直接用 NFS 上的项目目录和 `openmm_dev`，和 V6 一样，不往 183 上拷任何东西 |
| 核数 / GPU | 32 个 MD 进程各 1 线程，另有 32 个 Sidecar 进程（numpy，大部分时间空闲）；不用 GPU |
| 预计耗时 | 依据是 V6 在 183 上的实测：32 个副本并行时每个约 1800–2000 步/秒，4×10⁶ 步用了 32 分钟。OPES 冒烟的单副本速度和 MetaD 相近（3100 对 3000），所以估计 **35–40 分钟** |
| 可续跑 | 可以：同一条命令从最近的 checkpoint 接着跑，最多损失 20 万步 |
| 输出 | `experiments/2026-10-20_opes_fes/runs/r<k>/`，按冒烟的大小外推每个副本约 6 MB，总共约 200 MB，放在 NFS 上，不进 git |
| 杀进程 | 只按 `pids.txt` 里的 PID 杀，杀之前先用 `ps -o pid,etime,cmd -p` 核对 |

## 分析（跑完以后做，几分钟；脚本在跑完之前写好，先拿冒烟的输出试一遍）

kernel 状态用 `OPESMethod` 按 `samples.jsonl` 重放得到。O-V3 已经证明重放和 Sidecar 逐位一致，所以可以重建任意时刻的状态。

1. **E2 重加权（主检查）：** w = exp(β V_t(x_t))。V_t 用 MD 实际施加的 bias，也就是表（节点值的自然样条，夹取到网格内），时序按 D1：kernel b 从 R_{b+1} 起生效。丢掉前 1 ns，直方图仍用 0.02 nm 的格子，和**格内平均的**精确 F 比（V6 的教训）。
2. **E2′：** 同样的重加权，但 V_t 改用直接求和。E2 和 E2′ 的差就是表的差异在 FES 上的影响（问题 2）。
3. **E1 bias 估计：** F̂ = −V/(1−1/γ)，V 用直接求和，取 t = 2、4、8 ns。已知的限制：V 的下限是 −BARRIER，所以 F̂ 在 F ≳ BARRIER·γ/(γ−1) = 32.7 kJ/mol 的地方会饱和，在 ε 起作用的边缘会偏；这部分只报告，不作判断。
4. **比较方式和 V6 相同：** 区域 U ≤ 30 kJ/mol；各副本先对齐常数；逐点算 z = (均值 − 精确)/SE，报告 RMSE、rms z、最大 |z|。检测力用"势垒差 1 kJ/mol"那条精确曲线作对照。**不设通过 / 不通过的门**（全局规则 §8）。

## 不做

- 不在 GPU 上跑（体系太小，这一步只看正确性）。
- 不跑 async 或多 walker（OPES 第一版只有单 walker，P2）。
- 不扫 σ、BARRIER 或网格（如果 E2 和 E2′ 差得明显，再另报计划）。
