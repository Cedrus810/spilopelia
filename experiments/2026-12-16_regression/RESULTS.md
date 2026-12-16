# 整组回归（2026-12-16，用户"跑回归"）

## 第一遍：`tests/run_matrix.sh all`（181，2080 Ti，openmm_dev）

- 命令：`PYTHONPATH=src:/home/ruigengji/molink tests/run_matrix.sh all -rfE --durations=40`，日志 `run.log`（`tests/_out/matrix_2026-12-16_172140_all.log` 同内容）。
- 结果：760 passed，2 failed，3 errors，267 skipped，1:31:06。
- 267 个 skipped 几乎全是 `tests/molink/`：这组要 `OM_ES_MOLINK_BUILD`，第一遍没设。
- 失败 / 错误与处理：
  - `opes_explore/test_opes_explore_runner.py`（1 failed + 3 errors）：sidecar 报 `AttributeError: 'OPESExploreMethod' object has no attribute 'calc_work'` 退出（rc 2），用完 3 次重启。原因：H107 在 `OPESMethod` 加了 `calc_work`，`summary()` / 沉积会读它，而 `OPESExploreMethod` 有自己的 `__init__`，没设这个属性。修复：`opes_explore.py` 的 `__init__` 设 `self.calc_work = False`（spec 本来就拒绝 opes_explore 带 calc_work）。
  - `lint/test_repo_rules.py::test_no_tmp_outputs`：`runtime/alchemy.py:115` 有一行没用到的 `import tempfile`。修复：删掉这一行。

## 第二遍（作废）：环境变量设错

- 我把 `OM_ES_MOLINK_BUILD` 设成了模块目录 `build_0.8.26`；它应该指 molink 的 CUDA 插件构建（`python/molinkforce.py` + `plugins/`），模块目录应设 `OM_ES_MOLINK_MODULES`。结果 225 failed（`RuntimeError: OM_ES_MOLINK_BUILD=...: no python/molinkforce.py or plugins/ there`），与代码无关。日志 `rerun_molink_0.8.26.log`。
- 这一遍里 `opes_explore/test_opes_explore_runner.py` 的 calc_work 修复已生效（3 个 setup error 消失）；剩下 `test_kernels_vs_plumed` 失败在最后一条断言：PLUMED 对照本身通过，失败的是用 `json.load` 数 `state.json` 里的 kernels，而 molink runtime（C2 / C3）现在把数组放进 `tables_<step>.npz`，JSON 里只剩 `{"$npz": "a0"}`。修复：该测试两处读 state 改用 `molink.runtime.sidecar_runner.read_checkpoint_state`。

## 第三遍（中途停掉）：整个 tests/molink

- 用户 12-16："就不能 局部 回归嘛？""你这个回归设计的不合理啊。。。"。tests/molink 在 0.8.26 上 12-15 已整组跑过（266 passed，`experiments/2026-12-15_molink_opes_d8/tests_molink_0.8.26.log`），本次没有改 MOLINK 代码，不该重跑；11:38 时停掉（PID 2727674），日志 `rerun2_molink_0.8.26.log` 不作结论。

## 局部：只跑修过的两个测试文件

- `opes_explore/test_opes_explore_runner.py`（calc_work 修复 + 读 state 改用 read_checkpoint_state）、`lint/test_repo_rules.py`（alchemy.py 删 import tempfile）：13 passed（1:56），日志 `local_fixed.log`。

## 结论

- 第一遍整组里的 2 failed + 3 errors 已修，修后对应文件 13 passed。
- tests/molink：用 12-15 的 0.8.26 整组结果（266 passed）。
