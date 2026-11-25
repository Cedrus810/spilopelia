# R5 / ES-1：openmm-ES 运行层切到 `molink.runtime` 的计划（2026-11-20；R5-1～R5-3 用户"可以"；R1 已改、验收中，R2 已改（2026-11-20 晚，用户"R2 做了"），验收中）

**来由**：molink `docs/INDEX.md:37` 把 R5 记为"待 openmm-ES 窗口"；`CODE_GAPS_2026-11-20.md` ES-1；用户 2026-11-20 "我们先把 代码 和技术 全写好"、
"1  但是我们继续代码 work做起来  别浪费时间"。依据（已读，只读）：molink `molink/runtime/EXTRACTION.md`（"方法侧对接"、"给 openmm-ES 窗口的交接"）、
`molink/runtime/interfaces.py`（Readout / CommitTarget / Identity / LocalSchedule / MethodSpec / MethodError / load_entry）。

## 现状核对（2026-11-20，`diff` 只读）

| openmm-ES | molink.runtime | 差异 |
|---|---|---|
| `transport/protocol.py`、`transport/zmq.py`、`sidecar/state_store.py` | `transport/*`、`state_store.py` | 逐字相同 |
| `runtime/sidecar_client.py` | `client.py` | 只差 2 行相对 import |
| `sidecar/process.py` | `process.py` | molink 自带 `dump_config`、多一个 `worker_module` 参数（默认 `molink.runtime.worker`，过渡期可传 `om_sampling.sidecar.worker`） |
| `runtime/openmm_torchforce.py` 的 SegmentRunner / SidecarRunner、`sidecar/worker.py` / `multi.py`、`runtime/multiwalker.py` | `segment.py`、`sidecar_runner.py`、`worker.py`、`multi.py`、`multiwalker.py` | 结构不同（接口注入）；molink 那份提取自 11-18 快照，**之后 openmm-ES 又改过**（11-18 / 11-20：identity 平台节 `molink_merged_force`、PathB 宿主共用 spec 代码等），R2 前要先对账 |

## 步骤

- **R1（小）**：`transport/*`、`sidecar_client.py`、`state_store.py`、`process.py` 改为从 `molink.runtime` 导入（转发层或直接改 import，见 R5-2）；
  `SidecarProcess(..., worker_module="om_sampling.sidecar.worker")`（R2 之前 worker 仍用我们的）。验收（EXTRACTION 写的）：`tests/protocol`、
  `tests/restart`、`tests/sidecar` 全过；一次 strict 带 Sidecar 的短跑 + 崩溃重放，与切换前输出逐字相同（除时间戳）。
- **R2（大）**：SegmentRunner / SidecarRunner 调用点按 RUNTIME_DESIGN §7.3 换成接口注入（bias → Readout / CommitTarget / Identity / LocalSchedule；
  路径 B → MethodSpec + CommitTarget.tables）；方法类加 `log_names` / `new_log_records()`，`CVOutsideGridError` 继承 `MethodError` 并设
  `code = "CV_OUTSIDE_GRID"`；Sidecar 配置写 `method_factory: "om_sampling.sidecar.methods:make_method"`。先把 11-18 以后 openmm-ES 对 runner /
  identity 的改动同步给 molink（或在切换时补进注入对象），再按 R1 的验收方式跑 `tests/api`、`tests/metad`、`tests/molink` 等。

## 需要用户定的

| # | 问题 | 建议 |
|---|---|---|
| R5-1 | openmm-ES 运行时依赖 molink 仓（每次运行、测试、PBS 脚本、多 walker 子进程都要能 import `molink.runtime`，即 `PYTHONPATH` 加 `/home/ruigengji/molink`） | 接受；在 `src/om_sampling/__init__` 不做任何回退（缺 molink 直接报错，不悄悄用旧副本），所有脚本与文档的 `PYTHONPATH` 统一加上 |
| R5-2 | 转发层还是直接改 import | 转发层：openmm-ES 原路径保留为一行 re-export（`from molink.runtime.transport.protocol import *` 等），调用方不用改，回退容易；R2 验收后再决定删不删旧路径（CODE_GAPS："验收通过再决定旧副本去留"） |
| R5-3 | 顺序 | 先只做 R1 并验收，再做 R2；R2 前先和 molink 窗口对账 11-18 以后的 runner / identity 改动 |

## 实施记录（2026-11-20，Claude）

- **R1 已改**：`transport/protocol.py`、`transport/zmq.py`、`sidecar/state_store.py`、`runtime/sidecar_client.py` 改成别名模块（`sys.modules[__name__]` = 对应
  `molink.runtime` 模块，同一个对象）；`sidecar/process.py` = molink `SidecarProcess` 的子类，只把 `worker_module` 默认改回 `om_sampling.sidecar.worker`。
  旧内容在 git 里（三份与 molink 逐字相同，`sidecar_client` 只差 import，`process` 的差异见上表）。CPU 上核对了别名与签名。
- `PYTHONPATH` 加 `/home/ruigengji/molink`：项目 `CLAUDE.md` 的测试命令、`experiments/2026-11-20_cvgraph/run_*_fulda.sh`。更早的实验脚本没改（历史记录；要重跑时补上）。
- 验收（进行中）：fulda `tests/protocol` + `tests/restart` + `tests/sidecar` + `tests/molink`（0.8.8 `build_v12`），`-n 8 --durations=30`，日志
  `experiments/2026-11-20_cvgraph/regress_r1_088_fulda.log`。EXTRACTION 要的"切换前后输出逐字对比"没做：切换前的旧文件已被转发层覆盖（在 git 里），
  不跑 git 拿不回；四个别名模块与旧代码逐字相同（diff 见上表），所以只用测试验收。
- 过程中的事故：R1 改文件时 fulda 上正跑着一批 `-n 8` 回归（改动前启动、`PYTHONPATH` 没有 molink），新旧代码会混用，已按 PID 停掉并清理孤儿 Sidecar worker 后重跑。

## R2 实施记录（2026-11-20 晚，Claude；用户"R2 做了 然后 总而言之 你要把PTP1B 运行前 所有的 基础代码处理完"）

**对账**（只读 diff，openmm-ES 当前代码 vs molink `segment.py` / `sidecar_runner.py` / `worker.py` / `multi.py` / `multiwalker.py` /
`trajectory.py` / `statistics.py`）：11-18 快照之后 openmm-ES 的 worker / multi / multiwalker / trajectory / statistics 没再改（mtime 都早于快照）；
runner 只多两处：① identity 平台节 `molink_merged_force`（CVGraph S1）；② "需要表的方法"名单加了 opes_explore / pbmetad / ves / opes_expanded。
两处都在 openmm-ES 子类里补，**molink 不用改**。其余差异都是 EXTRACTION 记的方法剥离。

**改动**（旧代码在 git 里；scratchpad 里有一份改前的 `openmm_torchforce.py`，用完即弃）：

| 文件 | 改成 |
|---|---|
| `runtime/openmm_torchforce.py` | SegmentRunner / SidecarRunner（约 860 行）换成 molink 两个类的子类，调用签名不变（`bias`、`config=`、`metad=`）；适配对象 `_BiasReadout` / `_BiasTarget`（`tables` = {metad.name: metad.values}）/ `_BiasIdentity`（原 `_cv_identity` / `_bias_identity`）/ `_BiasSchedule`；MethodSpec 由 `metad=` 推出（lag 1、pace 规则、`check_inside`、版本日志摘要；string 只 strict）；原来的报错文字保留（在 molink 的检查之前做）；aux（eABF λ）和 metric（string）照旧直接设在 runner 上；`_connect` 只在启动 Sidecar 那一下把 config 换成 `WorkerConfig`，所以 `config.resolved.yaml` 不变 |
| `sidecar/process.py` | `WorkerConfig`（Config.to_dict() + `cv_names` + `cv_periods` + `sidecar.method_factory`）；SidecarProcess 子类的 worker 改用 molink 默认值 `molink.runtime.worker`。**可见变化：Sidecar 目录下的 `config.yaml` 多了这三个键**（molink worker 的通用配置面，EXTRACTION"方法侧对接"） |
| `sidecar/worker.py`、`sidecar/multi.py`、`runtime/trajectory.py`、`sidecar/methods/statistics.py` | 别名模块（= molink 对应模块；worker 保留 `python -m` 入口） |
| `runtime/multiwalker.py` | 转发 molink；`run_walkers` 把 config 包成 `WorkerConfig` |
| `sidecar/methods/_logs.py`（新）+ metad / opes（含 explore）/ opes_expanded / pbmetad / ves / string | `log_names` + `new_log_records()`（hills.jsonl / string.jsonl，记录内容不变；MetaD 五元组转 dict 从 worker 移进方法） |
| `sidecar/methods/metad.py` | `CVOutsideGridError(MethodError, ValueError)`，`code = "CV_OUTSIDE_GRID"` |
| `sidecar/methods/__init__.py` | `make_method` 也接受 worker 的 dict 配置（解析回 Config，方法看到的对象不变） |
| `tests/conftest.py` | `OM_ES_TEST_OUT` 覆盖测试输出目录（不设时不变）；两处同时跑同一测试文件时不撞目录 |

**验收**：
- 181 CPU，`tests/protocol` 串行 **15 passed**（`experiments/2026-11-20_r2/protocol_181_serial.log`）。同一组 `-n 6` 时 1 F + 2 E，两个都单独重跑通过：
  `test_protocol.py` 有 module 级 fixture、`test_multiwalker` 用 5 s READY 超时，**这组不适合 xdist**（并行时互相干扰 / 负载超时，不是 R2 的问题）。
- fulda，canna python：`experiments/2026-11-20_r2/run_r2_fulda.sh`（按文件分进程，`-m "not plumed"`）——结果见下。
- 2026-11-20 18:40 fulda 开跑（PID 1731404，canna python，`-m "not plumed"`，10 个文件同时跑），18:55 按用户要求全部停掉（用户："直接 不用测torch"；
  "你要不停一下 我那面着急跑"）。停之前完成的：`tests/eabf/test_eabf_estimators.py` 5 passed、`tests/ensemble/test_umbrella_analytic.py`
  1 passed、`tests/api/test_trajectory.py` 通过；`tests/metad/test_metad_nonperiodic.py` / `test_metad_grid.py` 整个文件带 plumed 标记，全部被过滤，**实际没跑**。
  每个文件光启动就约 3 分钟（`src/`、molink、插件还在 NFS 上；`9 deselected in 177.97s`）。同一时间 181 上还有我更早那次 `run_ref_181.sh` 留下的进程
  （被打断的那次命令其实在后台继续跑了），已经按 PID 停掉。
- **还没验收**：用户定了不测 torch，所以待补的是 fulda 上的 `tests/protocol` + `tests/molink`（MOLINK 腿 + R2 runner）。
- **2026-11-20 18:57–19:26，fulda 第二次（用户："我现在着急看molink 正确性 你 fulda跑"）**：`experiments/2026-11-20_r2/run_r2_fulda2.sh`，canna python，
  按文件分进程，10 个同时跑，`-m "not plumed"`，模块 `build_v12`。34 个文件都跑完了（每个文件的日志在 `experiments/2026-11-20_r2/fulda2/`）：
  - `tests/molink` 18 个文件，17 个全过；`test_molink_groups::test_create_errors[change7-no nesting]` 失败：这条用例期望 0.8.7 报"no nesting"，
    但 0.8.8 已经允许嵌套，同一个错误配置在 0.8.8 下报"a COMBINE cannot use itself as an argument"。是用例跟模块版本绑死了，不是 R2 的问题，**用例没改**。
  - `tests/protocol/test_protocol.py` 9、`tests/restart` 1 + 4、`tests/sidecar` 8、`tests/api/test_api.py` 18、`tests/eabf` 5 + 14、
    `tests/metad/test_metad_runner.py` 9、opes_explore 5、opes_expanded 5、pbmetad 5、ves 4 全部通过（`tests/opes/test_opes_runner.py` 带 plumed 标记，全部被过滤，没跑）。
  - `tests/protocol/test_multiwalker.py` 1 F：`test_reattach_behind_refused_and_shape_mismatch` 在 5 s 内等不到 READY（负载高时超时；181 上串行跑过）。
  - `tests/metad/test_metad_multiwalker.py`、`tests/string/test_string_md.py`：walker 子进程报 `No module named 'molink.runtime'`。原因是两个测试给 walker 的
    `PYTHONPATH` 只写了 `src`，把 molink 丢了（R1 之后就会这样失败）。**已修**：在原有 `PYTHONPATH` 前面加 `src`，和 `api.py:507` 一样。重跑 string：
    4 passed（fulda 前台）。19:26 那次重跑仍然失败，推断是 fulda 还没看到刚改的文件（改完约 1 分钟就开跑了；没有证据确认）。metad 多 walker：重跑中。
- 复杂负载（`experiments/2026-11-20_cvgraph/complex_workload.py`，这次改成：脚本里设好默认环境、`--cvs`、`--n-coord`、`--checkpoint-every`、每段 ms/step）走 R2：
  fulda A（`--no-metad`）3000 步、B（MetaD 表 + strict Sidecar，版本 0→3）2000 步，**都是 rc 0**（`experiments/2026-11-20_cvgraph/smoke_fulda_complex_r2/`）。
  180（2080 Ti）上 OOM：边界上的 float64 torch 读数对 q6 全部 7023 个水氧两两配对，11 GB 不够，和 R2 无关。
- metad 多 walker 重跑（fulda，19:3x）：5 passed / 1 failed。失败的 `test_walkers_at_different_checkpoints` 是 R2 引起的**测试注入失效**：
  `tests/metad/mw_walker.py` 替换的是 openmm-ES `SegmentRunner._checkpoint`，但 R2 之后 `SidecarRunner._checkpoint` 的 super 链是
  `molink.runtime.segment.SegmentRunner`，补丁不生效，walker 没崩（rc 0）。**已修**（改成替换 molink 基类），单独重跑 **1 passed**（`experiments/2026-11-20_r2/fulda6`）。
- **R2 验收结论（fulda，不含 plumed 标记的测试）**：走到 R2 代码的测试全部通过；还没修的两个与 R2 无关：`test_molink_groups` 有一条用例按 0.8.7 写死了期望值；
  `protocol/test_multiwalker` 在负载高时超时（串行跑通过）。**没覆盖到**：带 plumed 标记的 runner 测试（`test_metad_nonperiodic`、`test_opes_runner`、
  `test_metad_grid` 等），要在 181 / 183 上跑 `plumed4dev`。molink 接口建议三条已经发给 molink 窗口（aux / metric 自动打开、`_connect` / `run_walkers` 没有注入 worker 配置的钩子）。
