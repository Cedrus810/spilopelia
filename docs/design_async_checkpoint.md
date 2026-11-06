# 后台写 checkpoint（方案 2026-11-05；2026-11-06 已实施，见文末「实施」）

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `docs/physics_contract.md` §3（Restart、Segment grid）、§4–§5（Sidecar 时序、MetaD 的 lag_pending） | 续跑的约定：state.json + Context checkpoint、colvar 截断、逐位复现 |
| `docs/protocol.md` §4（Checkpoint = a message）、§5（pending buffer、checkpoint 那一行、D4 背压）、§7（多 walker 的 checkpoint 屏障、保留两个 checkpoint、`resume_from`） | MD checkpoint 和 Sidecar 状态是怎么绑在一起的 |
| `src/om_sampling/runtime/openmm_torchforce.py`：`SegmentRunner._checkpoint` / `_start` / `_resume` / `_run` / `close`，`SidecarRunner._checkpoint` / `_extra_state` / `_run` | 要改的代码 |
| `src/om_sampling/runtime/multiwalker.py`（resume_from 的选择） | 多 walker 续跑依赖磁盘上有哪些 `state_<step>.json` |
| `experiments/2026-11-05_metad_profile/RESULTS.md` | 为什么要做：每次 checkpoint 0.6–1.85 s，全在关键路径上 |

## 0. 用户原话

- 2026-11-05："是的 还有 准备  搞 medad 性能 先看看代码提前优化一波"
- 2026-11-05："继续修"（回答"要我先写一份后台写 checkpoint 的方案给你看吗？"）；随后打断 ssh 查其他机器的操作："先给方案 然后准备大修"
- 2026-11-06（对第 3 节 C1–C3）："c1默认开允许管。 c2 是不是 可以去掉啊（兼容性？ ）  C3 现在没有了"

## 1. 问题（已测，181，`experiments/2026-11-05_metad_profile/`）

- DHFR strict MetaD，`checkpoint_every` 20 段：每次 checkpoint 1.85 s，去掉多余的 stat 后 0.62 s（NFS，波动大）。时间花在往 NFS 写 3.9 MB `.chk` + 0.3 MB `state.json`，主要是关文件时等刷盘。
- 这段时间里 GPU 闲着：`_checkpoint` 在主线程同步写完才回到 `integrator.step`。
- 5090 上 10,000 步约 1.5 s（按 φ/ψ MOLINK 的每步推，推断），所以每 20 段一次 checkpoint 时，写盘和算 MD 同一个量级。

## 2. 方案

把 checkpoint 分成两半：

| 同步（主线程，checkpoint 边界上，和现在一样的时刻） | 后台（一个写线程，和接下来的 `integrator.step` 重叠） |
|---|---|
| `context.createCheckpoint()` 得到 bytes；组 `state` 字典并**立刻序列化成字符串**（快照：之后 pending、表、lag_pending 再变也不影响已序列化的内容）；Sidecar 的 CHECKPOINT / CHECKPOINT_DONE 照旧在这里等 | 按现在的顺序写：`.chk.tmp` → rename → `state.json.tmp` → rename →（`keep_checkpoints > 1`）`state_<step>.json` → 清理旧 checkpoint |

不变量（实现时逐条对照）：

1. **同一时刻最多一个写任务在飞。** 下一次 checkpoint 先等上一次写完（join）。所以磁盘上最新的完整 checkpoint 最多落后一个 checkpoint 间隔。
2. **每个文件仍是 tmp + rename**，`.chk` 先于 `state.json`（state.json 引用 `.chk` 的名字），清理在 state.json 换上之后。和现在的顺序一样。
3. **写失败不能静默。** 写线程的异常保存下来，在下一次 checkpoint 的 join、`run()` 结束、`close()` 时在主线程抛出。上一个完整 checkpoint 不受影响。
4. **`run()` 返回前、`SidecarRunner` 发 BYE 前、抛 `SidecarError` 前都先 join。** 所以"run() 返回 = 最终 checkpoint 已落盘"这一点和现在一样；async 的 D4 路径（"写完 checkpoint 再报错退出"）也一样。
5. **崩溃语义不变。** 写到一半崩溃 = 现在"checkpoint 之前崩溃"：tmp 没换上，续跑用上一个 checkpoint；那个 checkpoint 自带当时的 pending buffer 和 Sidecar 状态，Sidecar 按 protocol §5 回滚、重放。colvar / bias_versions / 轨迹本来就在续跑时截到 state 的 step。
6. **多 walker**：每个 walker 自己写；启动器按"所有 walker 都有的最新 `state_<c>.json`"选续跑点，`keep_checkpoints` 2 保证总有一个共同点。一个 walker 的最新写没完成就崩溃，等于它停在上一个 checkpoint，启动器已经处理这种情况（protocol §7）。
7. **续跑（`_start` / `resume_from` 改 state.json）不走后台**，仍同步。

## 3. 要你定的

| # | 问题 | 建议 |
|---|---|---|
| C1 | 默认开还是关 | **默认开**，加 `run.async_checkpoint: false` 可以关（一个开关，不是门）。**用户定：默认开、允许关**。（实施中曾把多 walker 默认改为关，用户 2026-11-06 问清区别后定："后台写就行"，多 walker 也默认开） |
| C2 | `state.json` 去掉 `indent=1`（只是排版，读的一方都是 `json.load`；序列化在同步那一半，体积小一些、快一些） | 去掉。**用户问兼容性；核对：src 与 tests 里读 state.json 的全是 `json.load`（`_start` 一处、测试十余处），新旧格式互读都没问题 → 去掉** |
| C3 | 改核心续跑路径前，先确认别的会话（abfe-ibs 等）现在有没有用 openmm-ES 跑（memory 里的规矩；我刚才要 ssh 查 180 / 183 被你打断了） | 你告诉我，或者让我查。**用户：现在没有** |

## 4. 验证（实施后，181）

| # | 检查 | 通过的样子 |
|---|---|---|
| V0（先做，决定写法） | OpenMM 的 `integrator.step` 是否释放 GIL：后台线程写一个大文件，主线程跑 step，看两者是否重叠 | 重叠 → 用线程；不重叠 → 写线程仍能在段边界的 Python 代码间隙推进，但重叠变差，改用子进程写或只把 close 放后台，回来再定 |
| V1 | 现有回归：`tests/restart tests/api tests/sidecar tests/metad tests/protocol` | 全过（含 strict 崩溃续跑逐位、多 walker、D4） |
| V2 | 新测试：写线程注入失败（目录只读 / mock 抛错） | 下一次 checkpoint 或 run() 结束时抛错，上一个 checkpoint 完好可续跑 |
| V3 | 新测试：后台写还没完成时 kill -9 MD（strict MetaD，带待提交更新） | 续跑与不中断的运行逐位相同 |
| V4 | 新测试：快照隔离——序列化之后改 pending / 表，写出的文件不变 | 文件内容 = 快照时刻 |
| V5 | 计时：`experiments/2026-11-05_metad_profile/profile_run.py`（molink，ck 20）前后对比 | 每次 checkpoint 暴露在主线程的时间从 0.6–1.85 s 降到 createCheckpoint + 序列化（预计几十 ms，没测） |

## 5. 不做

- 不改 checkpoint 的内容、频率、文件名、保留策略。
- 不把 checkpoint 写到本地盘再拷（多一份路径要管，收益和后台写重叠）。
- 不动 Sidecar 侧（它的状态本来就随 CHECKPOINT_DONE 进 MD 的 state.json）。

## 实施（2026-11-06，`experiments/2026-11-06_async_checkpoint/`）

- **V0**（`v0_gil.log`，181，DHFR）：`integrator.step` 期间后台纯 Python 计数器的进度是同长 sleep 的 0.78–0.96 → step 释放 GIL；
  4 MB 写 NFS（单独 377 ms）与 `step(5000)`（1419 ms）同时进行时主线程仍 1419 ms → 用线程。
- 代码：`SegmentRunner(async_checkpoint=True)`、`_checkpoint`（同步一半）/ `_write_checkpoint`（磁盘一半）/ `_join_writer`；
  `run()` 返回前、`SidecarRunner` 发 BYE 前、D4 的 `SidecarError` 前 join；`close()` 在异常路径上 join 但只记日志不抛；
  `state.json` 紧凑（C2，`resume_from` 改写的那份也是）；api `run.async_checkpoint`（默认 true，记进 run.json）。
- 测试 `tests/restart/test_async_checkpoint.py`（V1–V4）：4 passed（`tests/_out/async_checkpoint_2026-11-06.log`）：async == sync 逐位；写失败在下一次 join 报出、
  上一个 checkpoint 可续跑逐位；**写到一半 kill -9** 后续跑逐位；写出的是快照。
- **回归发现的问题与修正（2026-11-06）**：完整回归 165 passed / 1 failed——`tests/metad/test_metad_multiwalker.py::test_walkers_at_different_checkpoints`：
  一个 walker 失败后启动器杀掉其他 walker，各 walker 最新的后台写没落盘，磁盘上的 checkpoint 各少一个（[150, 75]，同步时 [225, 150]）。
  这会破坏 protocol §7 的"共同续跑点"界（walker 之间磁盘上的差可达两个间隔，保留 2 个不够）。修正：
  ① `SidecarRunner._checkpoint` 在**发 CHECKPOINT(c) 之前** join 上一次写入（Sidecar 的 checkpoint c 一成立，每个 walker 都已有 c−1 落盘，界恢复）；
  ② ~~多 walker 默认同步写~~ → **用户 2026-11-06："后台写就行"：多 walker 也默认后台写。** 代价：一个 walker 失败、其他 walker 被杀时，
  续跑点可能早一个 checkpoint（多算一个间隔）；有了 ①，共同续跑点总是存在。测试改为两种都接受（walker 0 在 225 或 150，walker 1 在 150，续跑后逐位相同）。修正后 `tests/restart tests/api tests/metad/test_metad_multiwalker.py tests/sidecar`：42 passed（`tests/_out/async_ckpt_fix_2026-11-06.log`）。
- **V5（fulda，5090）**：DHFR strict MetaD，checkpoint 每 20 段，10 万步：MOLINK 同步写 31.3 / 33.2 s，后台写 22.9 s（不写 checkpoint 的参照 22.3 s）；
  TorchForce 77.9 → 70.1 s。见 `experiments/2026-11-05_metad_profile/RESULTS.md` V5 一节（批次第 1 个 run 偏慢，猜冷启动，未核实）。

## 未确认（Claude 推断）

- ~~OpenMM 的 SWIG 包装在 `step()` 期间释放 GIL：没核实（V0）。~~ V0 已测：释放。
- `createCheckpoint()` 本身的耗时（DHFR 3.9 MB）在几十 ms 以内：没测。
- 5090 上 10,000 步约 1.5 s：由 φ/ψ MOLINK 的每步 0.145 ms 推出，MetaD 在 5090 上没测。
