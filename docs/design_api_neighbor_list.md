# `api.Job` 的邻居表入口（2026-11-15，施工前方案）

来由：STATUS 工作顺序第 4 项最后一条 / Atlas §7 "E1 接口缺口"：`hydration_neighbor_list`（模块 0.7.0）和 `steinhardt_neighbor_list`（0.8.3，LOCAL 对 0.8.5）
只是 `PathAMolink` / `PathBMolink` / `PathBEABFMolink` 构造函数的参数，`api.Job` 的 `run:` 没有对应的 key（`RUN_KEYS` fail closed，`runtime/api.py:64`）。
用户 2026-11-15："好的 然后 还有哪里 没做完 （ 等一起 做完了 跑回归"。

## 必读

| 文件 | 为什么读 |
|---|---|
| `docs/design_v1_tool.md` §2–§3（T6 run 键、T7–T10 身份与续跑） | `run:` 的 fail-closed 规则；哪些东西进 `identity.json`、改了就拒绝续跑 |
| `runtime/api.py`（`RUN_KEYS`、`_build`、`run.json`） | 现有接线：`force_backend` 进身份的 platform 段，切换时像换平台一样拒绝 |
| `experiments/2026-11-11_molink_neighbor_hydration/RESULTS.md`、`experiments/2026-11-13_steinhardt/RESULTS.md`、`experiments/2026-11-14_local_q/RESULTS.md` | 邻居表模式和全部对**逐位相同**的证据（能量、力、轨迹、路径 B、续跑） |

## 1. 事实

- 邻居表模式只改"哪些对被看"，不改数：cutoff 内的对总在表里，表外的对 σ 和梯度精确为 0；三个 RESULTS 都有 list == all 逐位（单点、轨迹 1000 步、路径 B 表、SegmentRunner 续跑）。
- 需要 molink 的 np- 构建（`MOLINKForce.addNeighborList`）；旧构建上 `PathAMolink(..., hydration_neighbor_list=True)` 已经会报清楚的错（`molink_force.py` `_attach_lists`）。
- TorchForce 腿没有邻居表。
- 性能：hydration 小组时邻居表略慢、大组快 2.4 倍；Steinhardt 在测过的规模上不快（7023 个中心时快 3 %）。所以默认关，由用户按体系开。

## 2. Claude 定的

| # | 选择 | 理由 |
|---|---|---|
| N-a | `run:` 加两个布尔键 `hydration_neighbor_list`、`steinhardt_neighbor_list`（默认 false），原样传给 PathA / PathB / PathBEABF 的 MOLINK 构造函数 | 和现有构造函数参数同名，一一对应，不新造概念；两类 CV 的收益不同，分开开关 |
| N-b | `force_backend: torch` 时任一键为 true → 报错（fail closed，同 T6） | TorchForce 腿没有邻居表；悄悄忽略会让用户以为开了 |
| N-c | 两个键都写进 `run.json`（provenance，T9） | 事后能查这次跑用的是哪种模式 |
| N-d | 测试：`tests/api`（CPU）加 run 键解析、torch + true 报错；GPU 一条：同一配置 list / all 两次 `Job.run`，`colvar.dat` 和末态逐位相同（fulda） | 照 `tests/api` 现有写法 |

## 3. 要用户定的

| # | 问题 | 选项 | 建议 |
|---|---|---|---|
| **N1（已定：(a)，用户 2026-11-15 "a"，回答"N1 选 (a) 不进运行身份吗？"）** | 两个键进不进运行身份（`identity.json`），即：中途改了开关，续跑要不要拒绝 | (a) **不进身份**，只记 `run.json`：数值逐位相同，改开关续跑结果不变，不该挡住续跑（全局规则 §8.3：门挡住正常工作就是门错了）。(b) **进身份**（像 `force_backend` 那样，改了就拒绝，`allow_platform_change` 放行）：最保守，但挡的是一个不改结果的开关 | **(a)**；证据是三份 RESULTS 的 list == all 逐位（含续跑） |

## 4. 实施（N1 = (a)）

`runtime/api.py`：`RUN_KEYS` 加两键、`run_opts` 读取（默认 false）、`_build` 传给三个 MOLINK 构造函数、torch 后端报错、`run.json` 记录；N1 = (b) 时再加进身份的 platform 段。
文档：`api.py` 文档字符串、`docs/design_v1_tool.md` T6 一行、STATUS。

## 5. 实施记录（2026-11-15）

- `runtime/api.py`：`RUN_KEYS` + `NEIGHBOR_KEYS`；只接受布尔值；`force_backend` 不是 molink 时为 true 就报错；传给 `PathAMolink.from_config`、`PathBMolink`、`PathBEABFMolink`；`run.json` 的 `run` 段记录；不进 `identity.json`。
- 施工时发现 `PathBEABFMolink` 原来**不接受**这两个参数（构造函数只有 `force_group`，`_cv_entries` 没传开关、也没挂表）：补上，同 `PathBMolink`。
- 测试：`tests/api/test_api.py` 新 `test_neighbor_list_keys_fail_closed`，`test_run_json_and_identity_contents` 加断言（键在 run.json、身份的键集合不变）——181 CPU `tests/api` 23 passed（`experiments/2026-11-15_molink_plumed_more/tests_api_181_cpu.log`）。
  GPU：`tests/molink/test_molink_api_nlist.py`（新；list 开 / 关两次 `Job.run` 的 `colvar.dat` 逐位相同、开着跑一半再关着续跑也相同）：2026-11-15 统一回归里通过（`experiments/2026-11-15_regression/`）。
