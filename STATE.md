# STATE（窗口 openmm-es-eb，2026-12-16）

## 在哪

- 12-15 / 12-16 横向铺功能（用户"横向做 做一大堆 往上堆一大堆功能 而不是 挨个打孔"）。H1–H136 已做完，清单和每项结果在 `TODOLIST.md` "1215｜横向功能"，汇总在 `docs/STATUS.md` 的 "Breadth features" 一条，用法在 `README.md` 能力表。
- H123 / H124 和 PLUMED 对照时改正了两处文档：vector_angle、contactmap_dist 与 PLUMED 的对应关系。定义没改，详见 TODOLIST 这两条。
- commit 草稿定稿：`.commit_drafts/2026-12-16_2007_breadth_H1-H136_final.md`（H1–H136 + 回归修复 + 用户同意放进来的 6 个文件），等用户执行 git。

## 下一步

1. 用户执行定稿草稿里的 `git add … && git commit`（本窗口不跑 git）。回归结果：`experiments/2026-12-16_regression/RESULTS.md`。
2. 接着按 TODOLIST "1215｜横向功能" 往下加（H137 起）；H137 以后的改动不在定稿草稿里，要另写。
3. molink 复核（共享边表 cutoff 契约、module_graph 的 assert / concurrent_modules）：用户 12-16 选择交给 molink-e6，molink-e6 回报已修好（证据 `/home/ruigengji/molink/experiments/2026-12-16_shared_edges/RESULTS.md` §5）。它报的 OpenMM 8.5.2 XML 问题（以 `"}` 结尾的字符串属性读回时丢掉最后的 `}`）：本项目序列化 System 的几处（api.py HMR clone、build.py、prep.py、check.py）都在加偏置力之前或只含标准力，没有核实到受影响的地方。
4. 没收尾的：
   - SERT 计时结果（`experiments/2026-12-15_sert_timing/RESULTS.md`）还没发给 IBS-OPES，当时没有在线窗口。
   - MTS 在 DHFR 上的稳定性 / 分布核对没做，要 GPU，先给计划表。
   - 0.8.26 没换进 `build/molink`，线上仍是 0.8.24。换之前先告诉 IBS-OPES，再问用户。

## 规矩（用户 12-16）

- fulda 上自己的作业一结束马上通知 molink / h-dex 等窗口；在 fulda 上看进程是否退出，不看 181 的 NFS 日志。
- 别的窗口的 fulda 通知不用逐条回复、不用向用户汇报。
- STATE 只写"在哪 / 下一步 / 指针"，不写过程和数字。
- 不跑整组回归：只跑本次改动碰到的测试文件（用户"不要反复反复 跑。。。 回归 你要跑你就 局部回归"）。用户说"跑回归"时也先列"改了哪些文件 → 哪些测试"，只跑这些；已有结果的组（如 12-15 的 tests/molink 0.8.26）不重跑（用户 12-16 "你这个回归设计的不合理啊"）。
- 测试命令带 molink 路径：`PYTHONPATH=../src:/home/ruigengji/molink`（在 tests/ 下运行）。

## 指针

- 状态与历史：`docs/STATUS.md`（Current snapshot）、`docs/INDEX.md`（模块版本表）、`TODOLIST.md`。
- commit 草稿（定稿）：`.commit_drafts/2026-12-16_2007_breadth_H1-H136_final.md`。
- PLUMED 输入输出：`src/om_sampling/spec/plumed.py`（解析，`python -m om_sampling.spec.plumed`），`src/om_sampling/diagnostics/to_plumed.py`（导出），`src/om_sampling/diagnostics/plumed_driver.py`（翻译与回放）。
- 本窗口实验：`experiments/2026-12-15_{tica_bus,bus_dz_scale,sert_timing}/`、`experiments/2026-12-16_mts_bench/`，各有 RESULTS.md。
- 机器：181 本机（GPU 测试）；fulda `cyanus@192.168.4.199`（5090，与 molink / h-dex 共用）。跑法见项目 CLAUDE.md。
