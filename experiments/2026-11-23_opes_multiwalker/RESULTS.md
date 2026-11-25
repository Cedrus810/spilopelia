# 1120-08 多 bias / 多 walker：施工与验证（2026-11-23）

设计稿 `docs/design_multibias.md`。施工依据：用户没有逐条回答 M1–M6；11-23 用户说"你负责 继续干openmm-ES 部分的代码 工作"，之后 Claude 按 §5 的建议施工（用户可以推翻）。顺序按 M6：多 walker OPES → composite + TorchForce 腿 → MOLINK 腿 → `opes_dg` 多分量。

## 1. 多 walker OPES_METAD（设计稿 §3）

代码 11-22 19:14–19:16 已经写好，当时交接里没有记：
- `OPESMethod.on_round`（`src/om_sampling/sidecar/methods/opes.py:272`）；
- `diagnostics.plumed_driver.opes_replay_multi`；
- api 对 `walkers > 1` 放行 `opes`（`runtime/api.py:256`）。

11-23 验收：

| 测试 | 机器 | 结果 |
|---|---|---|
| `tests/opes/test_opes_multiwalker_replay.py`：`on_round` 对 `mpirun -np N plumed driver --multi N` 的 OPES_METAD WALKERS_MPI | 181 CPU | **4 passed**（32 s）。3 组用例（2 walker 2D 周期、3 walker 1D 非周期、2 walker inf + FIXED_SIGMA + 压缩）：核中心完全相同，σ / 高度 / logweight / V / rct / zed / neff 都在测得舍入噪声的 10 倍内；反向对照（逐个 walker 沉积）高度相对差 6.06，远大于容差 2.4e-12。日志 `tests/_out/opes_mw_2026-11-23.log` |
| `tests/opes/test_opes_multiwalker_runner.py`（新写）：2 个 ala2 walker 进程，CUDA mixed | 183（2080 Ti） | **4 passed**（2 分 37 秒）：strict 对本地参考逐位相同（位置、速度、24 个核 / 12 轮，压缩后 13 个）；walker 崩溃后全体续跑逐位相同；Sidecar 崩溃、重启、重同步后逐位相同；async 每个 (step, walker) 的核恰好一次，commit 都在 activation − 1 之前。日志 `run_runner_test.log` |

## 2. composite 方法（设计稿 §2 / §4，M1 = 方法层，M2 = OPES + OPES）

新代码：
- `src/om_sampling/sidecar/methods/composite.py`：`CompositeMethod`。每个表 bias 对应一个现有方法实例，按各自 PACE 沉积；RESULT = {各分量表名: 表}；没有沉积的分量用缓存的表；state 按分量存；日志写 `hills_<bias>.jsonl`。
- `runtime/openmm_torchforce.py`：`PathBMulti`（K 个单表 force）；`_BiasTarget`、`_BiasIdentity`、`SidecarRunner` 改成支持多张表（每个分量的 PACE 必须是 segment × stride 的整数倍）。
- `runtime/api.py`：`sidecar.method: composite` 时允许多张表，接到 `PathBMulti`（两条腿各自的单表 force）；这时不做 MOLINK 合并（S1），否则 K 个表模块都会带上静态项。

这一版不做：分量冻结、多 walker composite、OPES_EXPLORE / VES / OPES_EXPANDED / PBMetaD / eABF 分量。

| 测试 | 机器 | 结果 |
|---|---|---|
| `tests/opes/test_composite_runner.py`（新写）：解析双阱 + y 轴锚点，ox = OPES(x)，PACE 50；oy = OPES(y)，PACE 100；Reference 平台 | 181 CPU | **4 passed**（2 分 19 秒）：strict 对"两个独立 OPESMethod + 两张 PathBMetaD 表"的本地参考逐位相同（位置、速度、colvar、两个分量的核）；ox 20 个核在每 50 步，oy 10 个核在每 100 步；MD 崩溃（ox 有待提交的表）后续跑逐位相同；两个分量各自对 `plumed driver` OPES_METAD 重放，中心 / σ / 高度差都是 0；拒绝：两个表 bias 但没写 composite、分量 PACE 75 不是 50 的倍数。日志 `tests/_out/composite_2026-11-23.log` |
| `tests/molink/test_molink_composite.py`（新写）：MOLINK 腿 | 183（2080 Ti） | 见 §3 |

PLUMED 语义核对：`OPESmetad.cpp:1013-1015` 的权重只用这个 action 自己的偏置加上 `EXTRA_BIAS`，所以两个独立 OPES action 互不计入，和 composite 一致。

## 3. MOLINK 腿与 Job

| 测试 | 机器 | 结果 |
|---|---|---|
| `tests/molink/test_molink_composite.py::test_molink_composite_crash_resume_and_parity`：DoubleWell2D，ox / oy = OPES(position x / y)，CUDA mixed | 183（2080 Ti），日志 `run_molink_composite_test.log` | **passed**：MOLINK 腿 MD 崩溃（第 325 步，最后 checkpoint 300）后续跑逐位相同（位置、速度、colvar、两个分量的核：ox 20、oy 10）。两张终态表放到新的 TorchForce / MOLINK 腿上，在 200 个随机位置比较 bias 组能量和力：MOLINK（mixed / double）对 TorchForce double，E 5.9e-6（界 1.8e-5），F 2.3e-4（界 6.8e-4）；界 = 3 × TorchForce 自身 mixed 对 double 的差 + double 舍入底 |
| `test_job_composite[torch / molink]`：`api.Job`，sidecar method composite | 181（2080 Ti），日志 `run_molink_composite_job_181.log` | **2 passed**：两个后端都能跑，ox 8 个核、oy 4 个核，identity 记了两个 bias。第一次在 181 上跑时，oy 把 y 推到 −1.025，出了网格 [−1, 1]，按规则停止（顺带验证了组合方法下的出网格停止）；之后把 Job 测试里 oy 的网格放宽到 [−1.5, 1.5]。183 上那次失败是 NFS 延迟，183 跑的还是改之前的测试文件 |
| `tests/analysis/test_opes_dg.py`（新增 composite 一项） | 181 CPU | **8 passed**。组合分量的 ΔG 与 numpy 用 V_ox + V_oy 手算的一致到 1e-9；反向对照只用 V_ox，偏 0.66 kJ/mol。第一版测试改过：本来用 iid 抽样对精确 ΔG、容差 4 × 块误差，但没探索区域的偏置平在 −barrier，权重重尾（20 万帧 n_eff ≈ 750），单次抽样会超出块误差（估计量在网格上的期望等于精确值，差 1e-15）；统计检验仍由单 bias 那项负责 |

用户 2026-11-23 中途说"别 183  跑  181"，之后的测试都在 181 上跑。

## 坑

- 183 上的作业写到 NFS 的日志，从 181 看会长时间停在开头几行（几分钟都不刷新）。要在 183 上直接读（`ssh korakuen@192.168.0.183 'tail …'`）。11-23 的 `run_fd.log` 看上去"丢了后半段"也是这个原因。
- `setsid nohup … & echo $!` 记下的 PID 是 setsid 的，不是作业本身的。现在脚本在第一行把自己的 `$$` 写进 `pids.txt`。

## 4. 回归（改动碰到的单表路径，181）

- CPU：`tests/api` + `tests/opes/test_opes_runner.py`，**29 passed**（3 分 16 秒），日志 `tests/_out/regress_1120-08_cpu.log`。
- GPU（2080 Ti）：`tests/molink/test_molink_new_tables.py` + `test_molink_pbmetad.py` + `test_molink_tables.py`，**29 passed**（3 分 50 秒），日志 `tests/_out/regress_1120-08_gpu.log`。
