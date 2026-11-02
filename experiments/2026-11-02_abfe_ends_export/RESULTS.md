# 2026-11-02 · 导出 13 条水合数 1D OPES run 的末态坐标（ABFE_IBS 会话 abfe-ibs-64 的请求；用户："你181 跑起来"）

- 脚本 `export_ends.py`：按 `<run>/config.resolved.yaml` 照 api.Job 的方式重建 System 和路径 A/B 的力（不建 runner，什么都不写进 run 目录），
  在 181（2080 Ti）上建 CUDA + run 的精度（mixed）Context，`loadCheckpoint(checkpoint_5000000.chk)`，写
  `<base>/ends/<run 名>.npz`：positions_nm（53150×3，getState 原样输出，没有重新包回盒子）、box_nm、step。
- 冒烟 1 条（`smoke.log`），其余 12 条（`run_rest.sh` / `run_rest.log`），每条 15.6–24.3 s。
- 核对（同一个量：读回状态的 float64 读数 nw vs 该 run `colvar.dat` 最后一行；colvar 是 `%.12e`，值约 10 时舍入上限约 5e-12）：
  13 条的 step = state.json = colvar 最后一行 = 5,000,000；|Δnw| 最大 4.7e-12，全部在舍入范围内。逐条数字在两个 log 的 JSON 行里。
- run 目录只读；新写的只有 `ends/` 下 13 个 npz。
