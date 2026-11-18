# VES_LINEAR_EXPANSION 第一版：审阅设计稿、实现、VE-V1–V3（2026-11-18）

用户原话（2026-11-18，逐字）："你看看 如果设计不合理  拟定 给你handoff了"。设计 `docs/design_ves.md`：Claude 对照 PLUMED 2.10.1 `src/ves` 审阅（§7，原稿备份
`design_ves.before_claude_review_20261118.md`），V1–V6 按原建议 + §7 拟定；实现记录在设计稿 §8。

## 审阅改了什么（详见设计稿 §7）

1. 区间外的样本不进 ⟨f⟩_π；零样本的迭代不更新系数（但迭代数照加）。
2. 区间外不停机（PLUMED VES 照跑：边界值、无力）；METAD/OPES 的 N1 停机不适用。2D 时一维出界的力处理不同——声明差异。
3. 首轮多一个样本（第 0 步也累积）。
4. 每轮样本数 = update_stride（段边界子采样），写明。
5. 规格补 `pace`、`targetdist_stride`。

## 证据

| 编号 | 内容 | 结果 |
|---|---|---|
| VE-V1（181，`plumed4dev`，`tests/ves/test_ves_replay.py`，10 s） | 同一串样本喂 PLUMED VES + OPT_AVERAGED_SGD 与 Sidecar，逐迭代比 ā、aux、梯度、Hessian、⟨f⟩_p，逐帧比 V、dV/ds | Legendre/uniform、Legendre/WT、Fourier/uniform、2D Legendre/WT：**逐位相同**；Fourier/WT：ā 8.4e-14、aux 1.2e-13、V 1.5e-13（界 3.9e-11 / 4.3e-10）。负对照（梯度反号 6.5、MD 用 aux 7.4、Hessian 丢 β 0.24、区间外不丢 1.1、首样本不计 4.5e-2；界 1.3e-12） |
| VE-V2（Reference） | 表 vs 解析 | 节点 ≤ 6e-14；内部（离端 ≥ 0.3 nm）误差 6.6e-5 → 3.7e-6（40 → 80 bins，比 17.8，O(h⁴)）；边缘格 7.5e-2 → 1.8e-2（自然端条件）；区间外能量 = 边界值（3e-14）、力 0 |
| VE-V3（Reference，`tests/ves/test_ves_runner.py`） | strict vs 本地 lag-1；lag-0 负对照；崩溃续跑；区间外 | 位置差 0、colvar 与系数逐位；lag-0 在第 60 步分叉（首次更新 50）；崩溃（260，checkpoint 250 带待提交）续跑逐位；区间 [−0.6, −0.4] 时 20/101 读数出界，跑完 1000 步，丢样本 18 |
| GPU 冒烟（181 2080 Ti，CUDA mixed，`smoke_ala2_api.py` → `smoke_ala2_api.log`、`smoke_181/ala2/`） | ala2 φ，Fourier order 6，WT γ 5，段 50 步、每 10 样本一次迭代，经 api.Job | 10,000 步约 1600 步/秒，续跑到 12,000 正常；24 次迭代、每次 10 个样本、系数在动；MOLINK 明确拒绝。冒烟通过，没跑长 |
| 回归（181） | spec、api、pbmetad、opes_explore、ves、metad 非周期 | 139 passed |

实现中发现并修的（都在本轮内）：周期 CV 没走 applyPeriodicity（Fourier 梯度差 8.9e-14 > 界）→ 补上后逐位；spec 序列化往返拒绝了派生的 grid_min / grid_max → 改为只接受与区间相同的值；
测试本地参考漏了首样本（SegmentRunner 第 0 步不调 `_boundary`）→ 在 `_fresh` 里补。

## 没做

- VE-V4（解析双阱上 VES 的 FES vs 精确解、系数收敛轨迹）：长任务，跑前报计划。
- 多 walker、MOLINK 腿、§6 列的其他 BF_/TD_/OPT_ 与选项。
