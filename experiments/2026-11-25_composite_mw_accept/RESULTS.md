# 1120-08 多 walker composite 验收 + 异步测试（2026-11-25，fulda RTX 5090）

用户 2026-11-25："直接 fulda 验收吧"。设计 `docs/design_multibias.md` §3a（用户"可以"）。脚本 `run_accept.sh`，日志 `run_accept.log`。
- 模块：`build/molink` = 0.8.19（由日志第一行的版本串确认）。
- molink 构建：`async-20261124T204854`。
- 10:12:19 开跑，10:15:53 结束。

## 结果

`tests/opes/test_composite_multiwalker_runner.py` **6 passed, 1 deselected**。没跑的那一项是对 PLUMED 的多 walker 重放：plumed4dev 只能在 181 / 183 上跑，11-25 已在 181 上通过，两个分量的差别都是 0。

体系：2 个 ala2 walker，CUDA mixed。op = OPES 作用在 phi，PACE 50；mp = well-tempered MetaD 作用在 psi，PACE 100。

| 检查 | 结果 |
|---|---|
| strict 和本地参考（独立的 OPESMethod 和 MetaDMethod，各自只收自己 PACE 上的那几轮） | 坐标、速度差 0；op 24 个 kernel、mp 12 个 hill 完全相同 |
| walker 1 在第 175 步崩溃，续跑 | 和不间断运行逐位相同 |
| 冻结（合成样本，op 冻结在 100） | op 只在 50、100 步沉积，mp 12 个 hill |
| **op 冻结在 300 的真实多 walker 运行，和带同样冻结的本地参考比** | 坐标、速度差 0；op 只在 50–300 步沉积且完全相同，mp 12 个 hill 完全相同；两个 walker 的 identity 都记了 `frozen_after_step` 300 |
| **冻结运行中 walker 1 在第 475 步崩溃（冻结之后），续跑** | 和不间断的冻结运行逐位相同 |
| **冻结运行的 async 模式**（第 200、400 步注入 0.5 s 延迟） | op 12 个 kernel、mp 12 个 hill；每个分量里每个（步, walker）都只沉积一次；18 次提交都满足"产出步 ≤ 生效步 − 1" |

`tests/molink/test_molink_async.py`、`tests/molink/test_molink_composite.py`，以及 `tests/api/test_api.py::test_multiwalker_composite_via_system_loader`：**8 passed，没有跳过**。
- 异步执行（之前的回归用旧构建时这两项被跳过了）：
  - q6 加邻居表：开、关异步 colvar 相同；先开异步跑一段再关掉续跑，和一直同步的结果相同；
  - composite：colvar 和两个分量的 kernel 都相同。
- 多 walker composite Job：MOLINK 路径（CUDA）和 TorchForce 路径（Reference）上，两个分量都在各自 PACE 上为两个 walker 沉积。
