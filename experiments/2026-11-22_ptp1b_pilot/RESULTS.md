# 1120-05 试点 OPES 结果（2026-11-23 分析）

实际跑的配置（与 `PLAN.md` 不同处照实写，是否经用户定在本目录里查不到记录）：

- PBS yayoi02 / yayoi03（RTX 3090），每节点 2 个作业各占一张卡（`pbs_opes{1,2,3}.zsh`）；PLAN 写的是 fulda 5090 串行。
- 只有 A 组：OPES_METAD(dwpd, rwpd)，σ 0.03 / 0.005 nm、barrier 50 kJ/mol、pace 500、网格 dwpd [0.4, 2.5]、rwpd [0, 0.3]（与 5 ns 短试相同；PLAN §4 的 σ 测定没有用上）；B 组（s_PDFG）没跑。
- closed / open 起点各 3 种子，每条 25,000,000 步 = 50 ns（PLAN 写 35 ns）。MOLINK `build/molink/` 0.8.15，strict Sidecar。
- 无偏 σ 测定（`unbiased/`，`pbs_unb*.zsh`）：19:39 启动，19:41 停，每条只写了 ~1.9 MB DCD，`run.log` 空，`.o` 没有 "done" 行；停止原因不知道。

## 运行

| 作业 | 结束 | 步数 | 速度（3090） | Sidecar 共等 |
|---|---|---|---|---|
| closed_s1 | 正常 | 50 ns | 1636 步/s | 1349 s |
| closed_s2 | 正常 | 50 ns | 1649 步/s | 1800 s |
| closed_s3 | 正常 | 50 ns | 1716 步/s | 1478 s |
| open_s1 | 正常 | 50 ns | 1817 步/s | 778 s |
| open_s2 | **CVOutsideGridError** step 2,805,000（5.6 ns） | | | |
| open_s3 | **CVOutsideGridError** step 8,915,000（17.8 ns） | | | |

两条报错都是 dwpd 超过网格上限 2.5 nm（2.531 / 2.512 nm）；dwpd 上方没有墙。`pbs_opes3`（closed_s3 + open_s3）没有 `.o` 文件。

## 状态（`analysis/transitions.py` → `analysis/transitions.json`，1 ps 一帧）

closed 盒子 = dwpd < 0.8689 且 rwpd < 0.0269（`docs/design_ptp1b_cv.md`）。open 两种判据：paper = dwpd > 1.0075 且 rwpd > 0.0590；pdfg = dwpd > 1.0075 且 D181ψ < 0 且 F182φ < 0（PLAN Q1 的建议，**用户未定**）。

| 作业 | dwpd 范围 nm | closed 占比 | open 占比 paper / pdfg | 进入盒子的顺序 | 往返 | PDFG 型（每 10 ns，C = 闭合型 D181ψ≈+2.4 / F182φ≈+1.0，O = 张开型） |
|---|---|---|---|---|---|---|
| closed_s1 | 0.68–1.99 | 0.6% | 35.2% / 23.8% | C → O（9.8 ns） | 0 | C O O O O O |
| closed_s2 | 0.75–2.12 | 0.1% | 9.0% / 9.4% | C → O（5.8 ns） | 0 | C C C C O O |
| closed_s3 | 0.66–2.21 | 0.6% | 31.9% / 30.2% | C → O（19.6 ns） | 0 | C C O O O O |
| open_s1 | 0.92–2.15 | 0 | 4.1% / 9.5% | O | 0 | O C C C C C |
| open_s2（5.6 ns） | 1.13–2.47 | 0 | 52.8% / 91.2% | O | 0 | O |
| open_s3（17.8 ns） | 0.92–2.45 | 0 | 16.3% / 23.2% | O | 0 | C C |

- 6 条都没有往返：closed 起点各翻进 open 一次后不再回 closed 盒子；open 起点从没进过 closed 盒子（dwpd 最低 0.92 nm）。
- PDFG 两个方向都翻过：closed 起点 C → O（5–40 ns 之间），open_s1 / open_s3 O → C 后一直保持闭合型，但 dwpd 没降到 0.869 以下。
- dwpd 大部分时间在 1–2.5 nm，两条撞到网格上限。

## ΔG（`analysis/dg_paper.json`，paper 判据，丢前 20%）

closed_s1–s3、open_s1：丢掉前 10 ns 后 closed 盒子 0 帧，ΔG 无定义（opes_dg 返回 null）。PLAN §5 进入正式阶段的条件（某组 ≥ 4/6 条有往返）不满足。

## 未确认（Claude 推断）

- dwpd 上方没有约束，偏置把大量时间花在 1.5–2.5 nm 的过度张开区，可能是回不到 closed 的原因之一；没检验。
- closed 盒子要求 dwpd 和 rwpd 同时很小，open_s1 的 PDFG 已回闭合型而 dwpd 停在 ~0.9 nm 以上，说明 dwpd 回落可能是更慢的那一步；没检验。
