# B4：OPES 终态偏置重加权 ΔG（2026-11-22）

设计：`docs/design_ptp1b_base.md` §4（B4）。代码：`src/om_sampling/analysis/opes_dg.py`。测试：`tests/analysis/test_opes_dg.py`。

## 用法

```bash
PYTHONPATH=src:/home/ruigengji/molink python -m om_sampling.analysis.opes_dg RUN1 RUN2 ... \
    --state "closed:wpd=0.6,0.9" --state "open:wpd=1.1,1.6" [--discard 0.2] [--blocks 4] [--ns-per-day X] [--points 10] [--out dg.json]
```
ΔG = G(第二个态) − G(第一个态)；输出 JSON：每条运行的 ΔG、块标准误、n_eff（全体 / 各态）、访问数；多运行的平均、标准差、标准误；前缀曲线（模拟 ns、GPU-hours、ΔG）。

## 验证（181，CPU，openmm_dev，2026-11-22）

`PYTHONPATH=src:/home/ruigengji/molink python -m pytest tests/analysis -s -p no:cacheprovider` → 6 passed（31 s）。

| 检查 | 比较的量 | 结果 | 容差与依据 |
|---|---|---|---|
| 向量化 V vs `bias_and_derivatives`（opes / opes_explore × 非周期 / 周期，周期 CV 取到 ±4 rad） | 每帧 V（kJ/mol） | max\|dV\| 1.8e-15 – 1.1e-14 | 64 eps ×（\|V\|max + kT）≈ 3e-13：只差求和顺序 |
| 解析双阱（4 kT 势垒 + 倾斜，网格 4001 点；从偏置分布 iid 抽 20 万帧） | 重加权 ΔG vs 网格精确 ΔG | 2.1995 ± 0.1647 vs 2.3440 kJ/mol（0.9 个块标准误） | 4 个块标准误（iid 帧，块误差是合理误差棒；种子固定） |
| 两态互换 | ΔG | 严格取反 | 逐位 |
| 丢弃 20%、4 块、n_eff、访问数 vs numpy 手算 | ΔG、块值、块标准误、n_eff | 一致到 1e-10 | 1e-9 相对（同公式，舍入级） |
| 两条相同运行 | 平均 / 标准差 / GPU-hours（单次会话 1 h 墙钟） | = 单条 / 0 / 2.0 h | 精确 |
| 两态重叠、非 OPES 方法 | 报错 | 报错 | — |

真实输出冒烟：`tests/_out/opes_runner/S`（11-07 的 Reference 解析双阱 OPES，41 帧、13 个 kernel）跑通，输出 `smoke_opes_runner_S.json`。帧数太少，数值本身没有物理意义（n_eff 3.8）；这份旧输出没有 run.json，GPU-hours 记 null（`wall_rate_note: no run.json`）。

## 限制

- 只用最后检查点的终态偏置（B4 建议）；前缀曲线也用终态偏置。
- GPU-hours：`--ns-per-day`，或单次会话运行的墙钟估计（含启动）；续跑过的运行不给。
- 态是 CV 盒子（闭区间、取交集）；周期 CV 的跨 ±π 区间没支持（要 lo < hi）。
- 方法只支持 `opes`、`opes_explore`（单 walker）。
