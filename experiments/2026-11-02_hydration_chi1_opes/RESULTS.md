# 2026-11-02 · 二维 OPES：口袋水合数 × Asn41 chi1（以 N–CG 距离表示），181（2080 Ti）冒烟

需求：ABFE_IBS 会话 abfe-ibs-8c（跨会话消息，2026-11-02）。1D 版 OPES 显示有一个和水数正交的慢变量，对方离线筛出的候选是 Asn41 chi1
（原子 N 647、CA 649、CB 651、CG 654）。以下的选择是 Claude 定的，不是用户决定。

## chi1 为什么用 N–CG 距离

- 水数是非周期 CV，chi1 是周期 CV。OpenMM 的 2D/3D 表只有一个 `periodic` 标志，混合周期在 `PathBMetaD` 里被拒绝
  （用户决定 N3，`docs/design_nonperiodic_tables.md` §4.2：先拒绝，padding 方案需要时再单独做）。这次不动这条决定。
- d(N, CG) 是 chi1 二面角的 1–4 距离；键长、键角固定时 d² = a − b·cos χ₁，所以它是 cos χ₁ 的单调函数，用现成的 `distance` CV，不加代码。
  和 cos χ₁ 一样分不开 +60° 与 −60°。已存帧里 +60° 一帧都没有出现。
- 已存帧检查（`chi1_frames.py` / `.log`，HSP90-25 rep1–3 × 3 段，window 3，共 3600 帧，只读）：原子是 ASN 41 的 N/CA/CB/CG（拓扑核实）；
  −75° 态 d = 0.3146 ± 0.0112 nm（范围 0.274–0.358），−170° 态 0.3790 ± 0.0063 nm（范围 0.360–0.398），两组不重叠；corr(d², cos χ₁) = −0.974。
  rep3 三段都停在 −75° 态，rep1/rep2 两个态都有。（log 里 −170° 态那一行的 χ 均值/SD 是对角度做线性平均，跨 ±180° 时无意义，不用。）

## 配置（冒烟用的就是这份，`smoke_2d.py`）

- CV：`nw`（hydration，r_on 0.325、r_off 0.375，同 1D）；`dncg`（distance，atoms [647, 654]，pbc 默认）。
- OPES：σ = [1.0, 0.008]，barrier 20 kJ/mol，pace 500，T 300 K；网格 nw [−2, 40] × 210（dx 0.2），dncg [0.22, 0.44] × 110（dx 0.002）。
  σ_d = 0.008：介于两个态内的 SD（0.011、0.006）之间；dx 按每个 σ 约 4–5 个格点取（contract §5 的 V4 用的是 σ = 2 dx）。
  dncg 网格两端离观测范围（0.274–0.398）都留了 ≥ 0.04 nm，远离最边上两格。barrier 沿用 1D 的 20（没有改的依据）。
- run：segment 500，checkpoint_every 4（冒烟），其余同对方 1D（mixed、LangevinMiddle 2 ps⁻¹、2 fs）。loader：`system_params` {ham rep1, start rep3_w2, state 0}。

## 冒烟结果

- 0 → 4000 步，再新建 Job 续跑到 6000 步：两段都正常结束；续跑从 checkpoint_4000 接上（bias version 7 → 11），身份检查通过，没有报错。
- OPES：12 次更新，11 个 kernel，表正常提交（strict，commit lag 1）。`state.json` 710 KB（含两份 211 × 111 的表）。
- 速度（runner 自己报的，2080 Ti）：首段 375–385 steps/s ≈ **2.6 ms/步**；续跑段 328 steps/s（包含续跑后的启动）。启动约 16–19 s（主要是 loader）。
  对照：1D 路径 B 在同一 System 的积分层是 1.72 ms/步（rep3 s5，`2026-11-01_hydration_cv`），不同 state/起点，只作量级参考。
- **Sidecar 的更新成本在涨**：每次 RESULT 的等待（strict 时 MD 只等 1 步，等待 ≈ Sidecar 计算 + 传表）从 0.011 s（1 个 kernel）涨到 0.047–0.050 s（9–11 个 kernel）。
  1D 版 10 ns 正式运行最后是 49 个 kernel，最后 500 次的平均等待 0.0003 s（网格 421 点）。2D 网格有 2.3 万个点。
  按 11 个 kernel 以内的斜率（约 0.0036 s/kernel）线性外推【推断，未测】：100 个 kernel 时每次约 0.37 s ≈ 0.7 ms/步，300 个时约 2 ms/步。
- 观测（单条、12 ps，不作结论）：dncg 在 8–12 ps 从 0.30 升到 0.378（落进 −170° 态的范围），这期间沉积的 kernel 最高 1.39 kJ/mol。

## 没做

- 10 ns 规模下 kernel 数和更新成本的实测；更粗的网格的对照。
- 4080 SUPER / 5080 上的 ms/步。
