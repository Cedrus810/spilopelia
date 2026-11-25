# 体现优势：第 1 层重测（0.8.15）、第 2 层完整作业、PTP1B 平衡（2026-11-22，fulda RTX 5090）

计划 `PLAN.md`；用户 2026-11-22 "现在先把 当前 眼前做了 跑"。脚本 `run_all.sh`，日志 `run_all.log`。

## 1. 1120-04 基准，MOLINK 0.8.15（`build/molink`），协议同上午（`../2026-11-22_bench_ptp1b/`）

ms/步（3 轮 × 10,000 步中位数；GPU 后端轮间 ≤ 0.5%）。上午与下午的 OpenMM / TorchForce / PLUMED 数字差 ≤ 1.3%（测量可复现）。

| 层 | OpenMM | MOLINK 0.8.14 → 0.8.15 | PLUMED 最好（线程） | TorchForce | S = PLUMED / MOLINK |
|---|---|---|---|---|---|
| C1 | 0.209 | 0.226 → 0.226 | 0.404（24） | 0.648 | 1.79 |
| C2 | 0.209 | 0.293 → 0.248 | 0.515（1） | 0.786 | 2.08 |
| C3 | 0.209 | 0.303 → 0.260 | 0.725（1） | 0.895 | 2.79 |
| C4 | 0.209 | 0.375 → 0.272 | 0.768（1） | 1.292 | 2.82 |
| C5 | 0.209 | 0.422 → 0.315 | 不支持 | 1.409 | — |

ΔT = T − T_OpenMM（µs/步）：MOLINK 17 / 39 / 51 / 63 / 106；PLUMED 195 / 306 / 516 / 559 / —；TorchForce 439 / 577 / 686 / 1083 / 1200。
对拍全部在界内（MOLINK 与 0.8.14 逐位相同，数字与上午一致）。

## 2. 完整自适应作业（C3 层 CV + 冻结谐振子 + OPES_METAD(dwpd, rwpd)，fulda 本地盘，`local_run/`）

第一次在 NFS 输出目录上跑，被写 checkpoint 的 NFS 卡顿拖住（一次停 115 s；当天有人在登录节点跑计算），作废；全部输入输出挪到 fulda 本地盘重跑（用户 "直接拷贝过去 重新测"）。

| 后端 | ms/步 | 依据 |
|---|---|---|
| MOLINK（0.8.15） | ≈ 0.29 | runner 日志 10,000 → 55,000 步 13 s（时间戳到秒，±8%） |
| openmm-plumed（PLUMED_NUM_THREADS 1，OPES_METAD 同参数，COLVAR 每 500 步、STATE + checkpoint 每 10,000 步） | 0.714 | 循环计时（55k − 5k）/ 50k |
| TorchForce | ≈ 1.53 | runner 日志 10,000 → 55,000 步 69 s |

静态偏置时（第 1 节）C3：MOLINK 0.260、PLUMED 0.725、TorchForce 0.895。完整作业里 MOLINK 多约 0.03 ms/步（Sidecar、读数、换表、checkpoint 摊下来），PLUMED 基本不变，PLUMED / MOLINK ≈ 2.5。TorchForce 多 0.64 ms/步，推断是路径 B 为表 CV（dwpd、rwpd）另建 TorchForce，CV 重复计算【未核实】。启动时间受 NFS 导入影响（100–240 s），不计。

## 3. PTP1B 两起点 1 ns NVT 平衡（310 K，本地盘）

`../2026-11-22_ptp1b_system/{closed,open}/equil.*`：温度 305.6–313.2 K，势能 closed −6.398e5 … −6.419e5、open −6.394e5 … −6.421e5 kJ/mol，无漂移。平衡后的 dwpd / rwpd 还没算（状态是否保持未核对）。
