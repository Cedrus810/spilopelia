# CVGraph 第一版：计划报告、S6 嵌套 combine（模块 0.8.8）、S1 一个作业一个 MOLINKForce（2026-11-20）

设计 `docs/design_cvgraph.md`。用户原话（2026-11-20，逐字）："可以 开始 你做吧"（写设计稿）；Claude 问"CG1–CG5 都按建议定吗？"
→ "可以"；GPU："fulda  今天下午你和molink 共用"、"就避开 181"。验证体系按用户"我们有先有的酶可以验证代码正确性"用 DHFR（另有 ala2、
单粒子双阱作确定性对照）。

## 改了什么

| 部分 | 内容 |
|---|---|
| 计划报告 CG-0 | 新包 `src/om_sampling/cvgraph/`（`plan`、`summary`）：宿主侧统计每条腿的 Force 数、每步 CV 计算次数、点 / pair 项 / MSD 条目的请求数与唯一数、hydration 对数、combine 深度与闭包；不建 Context |
| S6 嵌套 combine | `cv/selection.py`（`combine_order` / `combine_depth` / `combine_closure`，成环 / 自引用 / 未知参数按名字拒绝）；numpy 参考按拓扑序；`CVSet` 按层求值（无嵌套 = 一层 = 原来的单次计算）；路径 B 的单 CV TorchForce 取传递闭包；`molink_force.py` combine 行在所有 CV 之后按拓扑序发；模块 0.8.8：允许 comb_arg 指 combine（行连续、内层行在前，create 检查），链式法则按层由外向内；PLUMED 输入生成与解析器放开嵌套；contract §1 改写（CG2） |
| S1 一个 MOLINKForce | `PathAMolink(merge=True)` 不建自己的 Force；`PathBMolink` / `PathBPBMolink` 把静态 bias 的 CV、term 行与全局参数放进同一个模块（`_table_module_cvs`、`_merged_globals`；`geom_bias_config` 拆出 `static_cvs` / `term_entries`）；`api.Job`：`run.cv_sharing`（默认 None），`_merge_molink_forces`：新运行合并，续跑跟随 identity，显式值与 identity 矛盾由身份检查按名字拒绝（CG3）；identity 平台节只在合并时写 `molink_merged_force: true`，所以 11-20 以前的作业续跑不受影响 |
| 模块构建 | `build.sh` 用 `OM_ES_MOLINK_BUILD_OUT` 编到 `build_v11/`（0.8.8，0 warning）；`build/molink/` 仍是 0.8.7（CG4：用户说"换"再换） |

## 证据

**计划报告（CPU，`plan_configs.py` → `plan_configs.json` / `.log`；`complex_workload.py --plan-only`）**

| 配置（DHFR） | 发现 |
|---|---|
| A 两个扭转 + 上下墙 + WT-MetaD | MOLINK 2 个模块，每步 4 次 CV 计算，只需 2 次（S1） |
| B 12 个重叠 coordination 窗口 + 一个 contacts | pair 项每步 14,474，唯一 pair 4,563（S2：约 3.2 倍冗余） |
| C rmsd ×2 同参考 + pathmsd s / z | MSD 条目每步 5，唯一 3（S4：两个 40 原子 MSD） |
| D 三层嵌套 combine | 深度 0 / 1 / 2，c3 的闭包 5 个 CV |
| 复杂负载（31 个 CV） | 未合并时 MOLINK 2 个模块、每步 33 次 CV 计算（ps / pz 两边各算，20 帧 MSD 每步 40 个）；pair 项 27,456 / 唯一 7,683；hydration 1,797,888 对 |

**S6（`tests/plumed_driver/test_combine_nested_plumed.py`，181 `plumed4dev`，在用户让避开 181 之前跑）**：ala2 21 帧，三层嵌套（外层先声明、
内含周期参数），readout / numpy vs PLUMED 每个 CV 在 1e4·eps64 界内（c3 1.1e-11 / 3.5e-11），偏置能量 3.9e-9 / 7.2e-9，力 7.4e-8 / 2.3e-7：
**PLUMED 接受 COMBINE 套 COMBINE，语义一致（CG2 的前置核对）**。

**`tests/molink/test_molink_cvgraph.py`（fulda 5090，0.8.8；`tests_cvgraph_fulda.log`、`tests_s1_resume_fulda.log`）**：11 passed + 改写后的续跑项 1 passed。

| 项 | 结果 |
|---|---|
| DHFR 嵌套 combine，MOLINK vs TorchForce double | E 2.8e-4（界 1.2e-3），F 4.2e-3（界 3.9e-2）；readout vs numpy 5.9e-12 |
| 有限差分（MOLINK double，6 原子） | 6.9e-4（界 1.4e-2，\|F\| 3.2）；第一版用例偏置中心选错（E ~ 8e5，界无约束力），改正后重跑（181 上，在"避开 181"之前） |
| 无嵌套配置 0.8.8 vs 0.8.7 | 6 帧 DHFR 能量与力逐位相同 |
| 路径 B 表 over 嵌套 combine | E 2.3e-7（界 2.7e-6） |
| create 报错 5 例 | 按文字匹配 |
| S1 DHFR 墙 + MetaD | 合并 1 个 Force、不合并 2 个；两者 vs TorchForce double 都在界内（E 1.1e-3 / 3.3e-3）；合并 vs 不合并 F 3.5e-4 |
| S1 identity 规则 | 四种情形全部按设计 |
| S1 合并布局崩溃续跑（单粒子双阱，strict Sidecar） | 位置 / 速度 / colvar 逐位相同，19 次换表 |

**被推翻的一项**：第一版的"ala2 经 api.Job 续跑 vs 不中断逐位"失败。区分检查 `diag_resume.py` → `diag_resume.json`：ala2（PME，CUDA）两次
**独立不中断**运行在最小化后第 0 步就不同，合并 / 不合并一样（a、b、c 三项都在第 1 行分开）。所以这项测试不成立，不是 S1 的问题；改成单粒子 runner 续跑。

**复杂负载冒烟（fulda，`smoke_fulda_complex.sh` → `smoke_fulda_complex.log`、`smoke_fulda_complex_v2/`）**：第一次用 build/molink 0.8.7，模块按名字
拒绝嵌套 combine（`smoke_fulda_complex_fail_087.log`，预期行为）；第二次 0.8.8：2000 步 + 续跑到 3000 步通过，484 步/秒 ≈ 2.07 ms/步（单次，不作
性能结论），identity `molink_merged_force: true`（S1 合并布局）。

## 收尾（11-20 傍晚）

- 计划报告新增 `molink_shared` 一节（S1 / S2 / S4 打开后的模块数、CV 计算、开关函数计算、MSD 条目；复杂负载：2 模块 / 33 / 27,456 项 / 40 → 1 / 31 / 7,683 / 20）、
  命令行 `python -m om_sampling.cvgraph.report CONFIG [--json]`（ala2 配置 CPU 上核对）、`api.Job` 在 run.json 每条记录里写精简的 `cvgraph`（实际用的布局 + 计数）。
- `tests/api`（fulda，CPU）：23 passed（`tests_api_fulda.log`）。
- molink 窗口用它的 M-B 新构建跑 openmm-ES `tests/molink`（0.8.7 默认路径）：175 passed、8 failed，8 个全是 0.8.7 按名字拒绝嵌套 combine 的
  test_molink_cvgraph.py 项（符合预期）；cvgraph 以外 171 项全过；S1 的 3 项在 0.8.7 上也通过（molink 窗口报告，本窗口未看原始日志）。
- S2（pair_share，模块 0.8.8 = `build_v12`）：`test_s2_pair_share_bitwise`（fulda，`tests_s2_fulda.log`）8,699 个 pair 项 / 2,457 个唯一原子对，
  共享开 / 关 mixed 与 double 的能量和力**逐位相同**（r0 不同、带截断的 CV 按开关参数分开）。第一次 molink 窗口补跑时这项在建 spec 时就失败：
  Claude 用了带下划线的 CV 名（`co_r0`，`spec/cv.py:104` 拒绝），改名后通过；另一次重跑因脚本写死了 `build_v11` 被 Claude 停掉（只跑了 12 s），脚本已改为默认 v12。
- S4-lite（完全相同的 rmsd → COMBINE(1 × 第一个)）：`test_s4_identical_rmsd_shared` 在 molink 窗口的补跑里通过（MSD 条目 3 → 2，两种都在 TorchForce 界内；
  molink 窗口报告，日志 molink `experiments/2026-11-20_mb_impl/runs/20261120T163052/fix_new_cvgraph_088.txt`，本窗口未看原始日志）。
  通用版（平方 / 非平方共用一个条目）要重构 MSD 梯度路径，收益只是一个小 MSD，不做。
- 0.8.8（v12）上 `tests/molink` 全套回归：fulda `-n 8 --durations=30`（用户"可以 加n -8甚至更多"），**进行中**；worker 大多在 D 状态等 NFS。

## 现场情况

- 下午 NFS 慢：181 上 `ls` 小目录 4 s，fulda 15 s；fulda 上的 Python 多次在启动阶段卡 D 状态（wchan `rpc_wait_bit_killable`）约 10 分钟。
  一次测试因 fulda 还没看到刚改的测试文件而"0 项收集"（没上 GPU），确认文件同步后重跑。
- fulda 与 molink 窗口共用：每次上卡前 `nvidia-smi` + 消息通知，PID 记在 `pids_fulda.txt`；进程都已退出。

## 没做

- S2（pair 跨 CV 去重）、S4（MSD 去重）：计划报告确认有重复，但按 11-07 的实测量级（5090 上 1e5 pair 约 0.019 ms/步），B / 复杂负载的整个 pair 计算只有几 µs；
  S4 只省两个小 MSD。S1 对比：molink 实测每多一个 Force +17–19 µs/步（molink `experiments/2026-11-20_ma_launch_share` 之后的 M-B 第 0 步，本窗口未复核）。
  S2 要重写 pair kernel 的归约结构。**是否继续做 S2 / S4 待用户定**（CG1 原定要做）。
- `build/molink/` 换成 0.8.8（CG4，等用户）；`run.cv_sharing` 的开 / 关性能消融（1120-07，要大卡计时）；`tests/molink` 全套在 0.8.8 上的回归。
