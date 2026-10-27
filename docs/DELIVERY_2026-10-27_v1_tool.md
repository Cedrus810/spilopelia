# V1 工具化包 · 交付报告（2026-10-27，待用户审阅）

**范围**：`docs/design_v1_tool.md`（2026-10-25 定稿）的本包六项中的第 1–3 项 + 包内验收。用户指令（2026-10-27）：
"先把代码写 + 交付报告，之后我去审代码"。**T1–T11 全部按设计文档每条的建议方案（"as written"）实现**，未自行
改动任何决策内容。第 4–6 项（分析模块、真实蛋白基准＋性能账本、TorchScript ML-CV 接入）按设计属于后续包，
本报告不涉及。

**本节点是 <cpu-host>（无 GPU、plumed4dev 不可用）**：全部验证为 CPU（Reference 平台）。181 上的 A1/A2 与 ala2
冒烟见 §6。

## 1. 交付内容（按 T1–T11）

| 决策 | 落地 | 位置 |
|---|---|---|
| T1 入口形态 | `api.Job.from_config` / `job.run(steps)`；按 bias kind 接线：metad/opes → `PathBMetaD`＋SidecarRunner，eabf → `PathBEABF`，静态 → path A（有 `sidecar:` 块则走 schedule 方法），无 bias → 只读 SegmentRunner；`sidecar.walkers > 1` → 本进程成为启动器（`runtime.multiwalker`）；从未一起验证过的组合 fail-closed：**最多一个表/扩展 bias**、**多 walker 只允许 method metad**（schedule/opes/eabf 多 walker 在 Sidecar 层本就不支持，api 提前拒绝） | `src/om_sampling/runtime/api.py`（新） |
| T2 积分器 | 固定 `LangevinMiddleIntegrator`，温度/摩擦/步长来自 `run:`；无其他积分器入口 | `api.py` `_wired()` |
| T3 体系加载 | Python 对象路径（system=/topology=/positions=/box=）＋注册表 `system: {loader: amber\|ala2\|analytic}`（`api.register_loader` 可扩展）＋`system_loader: "module:function"` 用户代码路径；不做力场构建 | `api.py` LOADERS |
| T4 种子/初态 | 一个 `run.seed`（缺省 20261025，写入 run.json）；walker k：积分器种子 `seed + k`、速度种子 `seed + 1000000 + k`（公式记录在 api 模块 docstring 与 run.json）；`run.minimize {tolerance, max_steps}` 仅 fresh start（续跑永不最小化，行为不变） | `api.py` |
| T5 examples | 四个跑 runtime 的例子全部改到 api 上（见 §3）；ala2 数据经 openmmtools 定位，`--ala2-dir` / `$OM_ES_ALA2_DIR` 可覆盖，全仓 examples 去绝对路径；`analytic_models/run.py` 保持原样（原生 OpenMM 冒烟，不经过 runtime，无从 api 化）；新增 `examples/user_system/`（loader 骨架，`python -m om_sampling.runtime.api` 直接跑） | examples/、configs/ |
| T6 config 键 | `run:` 恰好接受 platform, precision, cuda_graphs, mode, segment_steps, checkpoint_every, steps, temperature_K, friction_per_ps, timestep_ps, seed, minimize；未知键报错列出允许集合（fail closed）；walkers 在 `sidecar:` 下（同现状） | `api.py` RUN_KEYS |
| T7 identity 内容 | fresh start 写 `<outdir>/identity.json`：每 CV `{kind, atoms(解析后), pbc, parameters(嵌套), units}`（二级结构 CV 含解析后的 segments；rmsd/path 存参考数组原样）、每 bias `{kind, cvs, parameters, update_schedule}`、`{segment_steps, update_stride, walkers, runner, mode}`、`{platform name, precision}`；**无 hash**，拒绝信息逐字段点名（"CV phi.atoms: [...] != [...]"） | `runtime/openmm_torchforce.py` `_identity/_write_identity` |
| T8 拒绝策略 | CV/bias 身份字段、segment 网格、update_stride、mode、walker 数任一变更 → 拒绝续跑（同身份延拓允许，测试有 `checkpoint_every` 不是身份的反例）；平台/精度变更默认拒绝，`allow_platform_change=True` 放行并告警"bitwise 保证失效"；**库版本漂移不属于身份**（属于 run.json 记录） | 同上 `_check_identity` |
| T9 provenance | `<outdir>/run.json`：fresh 写入、每次续跑追加一条记录；内容 = python/openmm/openmm-torch/torch/numpy 版本、平台名＋实际传入属性、派生种子（单 walker 或每 walker）、代码版本 = `om_sampling.__version__` ＋ 可选 `OM_ES_CODE_VERSION` 环境变量（PBS 可设；**不跑 git**） | `api.py` `_record_run_json` |
| T10 旧输出 | 无 identity.json 的目录默认拒绝续跑并说明原因；`allow_legacy_resume=True` 放行且日志声明未查身份 | `_check_identity` |
| T11 验证矩阵 | 四个 pytest 标记 `cpu/plumed/gpu/crash`（pyproject 注册，**28 个现有测试文件按 local project notes 的节点需求逐文件打标**）＋ `tests/run_matrix.sh {cpu\|plumed\|gpu\|crash\|all}`（选组跑、日志写 `tests/_out/matrix_<日期>_<组>.log`、自动设 plumed4dev 的 LD_LIBRARY_PATH）＋ `docs/VALIDATION.md`（行=CV/方法，列=四组，格=日期＋证据指针；手工维护） | pyproject.toml、tests/run_matrix.sh、docs/VALIDATION.md |

runner 侧 identity 与 api 解耦：`SegmentRunner/SidecarRunner` 直接可用（`allow_platform_change` /
`allow_legacy_resume` 构造参数），不经过 api 的老脚本行为不变，只是 fresh 时多写一个 identity.json。

## 2. 实现中发现并处理的问题

1. **walker 子进程 outdir 重定向缺失（本次真 bug）**：api 启动器派生的 walker 进程起初写在顶层 outdir，
   两个 walker 互相覆盖 checkpoint。修法：`walkers>1 且 walker_id 给定` 的 Job 自动把 outdir 指到 `<outdir>/w<k>/`
   （与启动器布局一致）。
2. **`sidecar: {method: schedule, walkers: >1}` 不是合法组合**：Sidecar 的 schedule 方法无 on_round（多 walker
   只支持 metad，D2）。api 在 from_config 即拒绝（原来要等 sidecar 子进程起来才报错）。
3. **openmm-torch（conda 装）没有包元数据**：`importlib.metadata` 抛 PackageNotFoundError。run.json 里该版本
   回退为 `"unknown"`（有元数据时记录真实值），测试按两种情况都验证。
4. identity 的 parameters 按 T7 嵌套成 `parameters` 子字典（BiasSpec.to_dict 本来是摊平的，已在
   `_cv_identity/_bias_identity` 重组），使 diff 信息带字段路径。

## 3. 改动文件清单

**新增**
- `src/om_sampling/runtime/api.py` — 统一入口（Job、LOADERS、ala2_data_dir、run.json、多 walker 启动、CLI）
- `tests/api/test_api.py`（17 个验收测试）＋ `tests/api/walker_case.py`（多 walker 测试的 system_loader 模块）
- `tests/run_matrix.sh`、`docs/VALIDATION.md`、本报告
- `examples/user_system/make_system.py` ＋ `user_system.yaml`
- `<local-drafts>/2026-10-27_v1_tool_api.md`

**修改（本批）**
- `src/om_sampling/runtime/openmm_torchforce.py` — identity.json 写入/校验（T7/T8/T10），`_start`/`_resume` 接入，
  SidecarRunner 把表/扩展 bias 计入身份
- `examples/harmonic_distance/run.py`、`examples/ala2_phi_psi/umbrella.py`、
  `examples/wtmetad_single_walker/wtmetad.py` — 改写到 api（各 ≤ ~45 行含 docstring）；
  `examples/sidecar_restart/run.py` 未改（继续复用 harmonic_distance 的 main）
- `configs/ala2_wtmetad.yaml`（＋`system: {loader: ala2}`、seed、minimize）、`configs/ala2_umbrella.yaml`
  （＋seed、minimize）
- `pyproject.toml`（markers）、`tests/conftest.py`（ALA2_DATA 加 `OM_ES_ALA2_DIR` 覆盖）
- 28 个 `tests/**/test_*.py` 各加一行模块级 `pytestmark`（纯 T11，无逻辑改动）
- `local project notes`、`docs/STATUS.md`、`docs/physics_contract.md` §3（identity 约定）

**注意（拆提交用）**：`docs/STATUS.md`、`docs/physics_contract.md` 工作区里同时有 2026-10-25 CV 批次的未提交
修改和本批增量，同一文件跨两批；28 个测试文件的 pytestmark 与 `pyproject.toml` 属于 T11，可单独成一条提交。

## 4. 本地验证证据（<cpu-host>，openmm_dev，2026-10-27）

| 验证 | 命令 | 结果 |
|---|---|---|
| api 验收套件（V-T1 tamper 矩阵 15 种篡改全拒＋反例；V-T4 provenance/identity 内容对活环境；V-T2 CPU 份额：system_loader 多 walker 经 api 启动器、ala2 loader 冒烟、MetaD 经 api；fail-closed 接线 8 例；不变续跑文件级 bitwise） | `PYTHONPATH=src python -m pytest tests/api -p no:cacheprovider` | **17 passed，约 40 s** |
| examples 冒烟（V-T3 CPU 份额） | `harmonic_distance --steps 40` 再 `--steps 80`（延拓）；`sidecar_restart --steps 40` 再 `80`；`python -m om_sampling.runtime.api examples/user_system/user_system.yaml` | 全部成功；run.json 记录 start→resume，种子 `31415 / 1031415` 符合 T4 公式；证据在 `experiments/2026-10-27_v1_tool_api/` |
| cpu 组一键跑（标记选择 + 脚本） | `tests/run_matrix.sh cpu` | **162 passed，75 deselected（gpu/plumed 标记），9 分 18 秒**；日志 `tests/_out/matrix_2026-10-27_064244_cpu.log` |

tamper 矩阵覆盖：CV 的 atoms/pbc/parameters/units、增删 CV、bias 的 kind/cvs/kappa/at/update_schedule、增删
bias、segment_steps、sidecar 的 mode/walkers/update_stride、平台名、精度、legacy 门、（反例）checkpoint_every
与 seed 变更不拒绝、未变更续跑成功。每次拒绝后断言 state.json 未被改动（fail closed）。

## 5. 与设计文档的两处刻意取舍（审阅时请重点看）

1. **`analytic_models/run.py` 未 api 化**：它不经过 runtime（原生积分循环＋FES 导出），套 api 会删掉它的
   per-step 读数与精确 FES 输出。V-T3 的"每个例子在 cpu 组跑通"对它照常成立。
2. **多 walker 只放行 metad**：设计 T1 只说拒绝未验证组合；这里把"多 walker"收紧为 method metad（D2 的
   验证路径；string 走实验脚本），schedule/opes/eabf 的多 walker 在 Sidecar 层本就不存在。若要放开需要先
   有对应方法的验证。

## 6. 不在本节点范围（181 待办）

- **A1**：`tests/plumed_driver/test_gyrate_position_ss_plumed.py`（2026-10-25 CV 批次的 PLUMED driver 对照）。
- **A2**：gyrate/position 的 GPU 冒烟＋CUDA Graphs＋frozen-module 力检查（`docs/design_v1_tool.md` §5）。
- **V-T2/V-T3 的 ala2 部分**：`umbrella.py`、`wtmetad.py`（含 `--walkers 3`）在 181 上冒烟（CPU 上只验证了
  ala2 loader 的 6 步最小路径，见 tests/api）。
- plumed / gpu / crash 三组经 `tests/run_matrix.sh` 全量回归（改动过 `openmm_torchforce.py`，按惯例 181 上
  提交前值得整套重跑）。

## 7. 建议审阅顺序

1. `src/om_sampling/runtime/api.py`（全部新代码的主体，~330 行）
2. `src/om_sampling/runtime/openmm_torchforce.py` 的 `_cv_identity/_bias_identity/_named_diffs/_identity/
   _check_identity` 与 `_start`/`_resume` 的两处接入（diff 集中）
3. `tests/api/test_api.py`（验收即规格：每条 T 决策对应的断言）
4. `examples/wtmetad_single_walker/wtmetad.py` 与 `configs/ala2_wtmetad.yaml`（改写前后对比最直观）
5. `docs/VALIDATION.md`（各格的证据指针是否与你的记忆一致——表是手工填的，最值得人核对）
