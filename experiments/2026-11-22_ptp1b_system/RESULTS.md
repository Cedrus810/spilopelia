# PTP1B 体系（1120-02，2026-11-22）

设计：`docs/design_ptp1b_cv.md` §1 / §3（P1 / P3 / P6 按建议，用户 2026-11-22 "往下走就行了"）。脚本 `build_system.py`，日志 `build.log`。

| 起点 | PDB | 残基 | 原子 | 水 | Na⁺ / Cl⁻ | 补的东西 | 最小化后能量（kJ/mol） |
|---|---|---|---|---|---|---|---|
| closed | 1SUG（1.95 Å，apo） | 2–284 | 48,652 | 14,659 | 43 / 40 | D284 的 OXT | −801,162 |
| open | 2CM2（1.5 Å） | 2–284 | 48,670 | 14,665 | 43 / 40 | G283 的 CA / C / O，整个 D284（SEQRES） | −800,848 |

两者蛋白部分相同：4,592 个原子、8 个 HIE；拓扑残基序号 = 天然编号 − 2。
做法：altloc A；去掉水和配体（GOL / TRS / MPD）；PDBFixer 补原子；Modeller 加氢（pH 7，HIS → HIE）；TIP3P、8 nm 立方盒、0.15 M NaCl 中和；amber99sbildn + tip3p.xml；PME 1.0 nm、HBonds；CPU 最小化（10 kJ/mol/nm，2000 步）。
输出：`closed/`、`open/` 下的 `start.pdb`、`system.xml`、`residues.json`、`build.json`；`api` 加载器 `openmm_xml`（`src/om_sampling/runtime/api.py`）。

与论文（Yeh 等 2023）的差异：力场少 "*" 主链修正；离子参数用 OpenMM tip3p.xml 的，不是 Åqvist；没加 SBL 约束；末端带电（论文没写）；步长、约束论文没写（Anton）。
还没做：短 MD 平衡（只做了最小化）；带 α7 的体系组（P1，需要给 2CM2 补模 α7，用户本地有 MODELLER）。

## 平衡后两起点的状态核对（2026-11-22 晚，`check_equil.py` → `check_equil.json`，CPU 参考实现）

论文两态盒子：closed = dwpd < 0.8689 nm 且 rwpd < 0.0269 nm；open = dwpd > 1.0075 nm 且 rwpd > 0.0590 nm。

| 起点 | dwpd (nm) | rwpd (nm) | 态 | D181ψ / F182φ (rad) |
|---|---|---|---|---|
| closed 最小化后 | 0.852 | 0.0125 | closed | 2.35 / 1.08 |
| closed 平衡 1 ns 后 | 0.856 | 0.0213 | closed（余量 0.013 / 0.0056 nm） | 2.67 / 1.14 |
| open 最小化后 | 1.250 | 0.0587 | between | −0.19 / −2.30 |
| open 平衡 1 ns 后 | 1.291 | 0.0551 | **between**（rwpd 低于 0.0590） | −0.74 / −2.26 |

open 起点平衡后 PDFG 仍是张开型，但按论文盒子不算 open；2CM2 晶体 rwpd 0.0595，只比张开阈值高 0.0005 nm。1120-05 开跑前要定 open 态的判据（`experiments/2026-11-22_ptp1b_pilot/PLAN.md` Q1）。
