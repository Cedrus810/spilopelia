# PTP1B composite 冒烟（2026-11-23，181，RTX 2080 Ti）

用户 11-23："他们先跑fulda 你冒烟"（fulda 先给 molink 用，这边在 181 上冒烟）。

**配置** `composite_closed.yaml`：
- CV 用试点第二轮 B 组的全集（含 cvpath `spdfg` / `zpdfg`），起点 closed，MOLINK 腿，CUDA mixed，seed 20261131。
- `sidecar.method: composite`，偏置三项：
  - `op` = OPES(dwpd, rwpd)，σ、barrier 50、网格同 A 组，PACE 500；
  - `os` = OPES(spdfg) 一维，σ 0.0298、网格 [0.5, 10.5] 1342 格（同 B 组的 s 轴），**PACE 1000**；
  - `wall` = dwpd 上墙（κ 5000，at 1.6）。
- 跑 50,000 步（100 ps）。脚本 `run_smoke.sh`，日志 `run_smoke.log`，输出 `run/`。

**结果**（`run_smoke.log`、`run/bias_versions.jsonl`、`run/sidecar/hills_*.jsonl`）：
- 正常结束，0 次重同步，Sidecar 一共等了 3.23 s。
- 沉积：`op` 100 次（每 500 步），`os` 50 次（每 1000 步），版本 99。
- CV 范围：dwpd 0.746–1.031，rwpd 0.010–0.051，spdfg 1.002–2.475，zpdfg −0.010–0.628。没碰到墙，也没出网格。
- 速度（日志里的累计步/s）：1055 → 1198，最后 10,000 步约 1,250 步/s（16:55:52 → 16:56:00）。参考：183 同型号卡上，A 组冒烟末段约 1,300 步/s，B 组约 870 步/s（`../2026-11-23_ptp1b_pilot2/RESULTS.md`）。不是同一台机器，也不是同一时间测的，只作量级参考。

**没覆盖**：100 ps 太短，没走到离路径远（z 大）的区域，所以 B 组 NaN（TODOLIST 1123-01，挂起）的那种情况这次没碰到，不能说明问题已经没有。
