# PTP1B OPES 短试（1120-05 第一道门，2026-11-22，fulda RTX 5090，本地盘）

用户 2026-11-22 "赶快跑！！！"。配置 `opes_{closed,open}.yaml`：起点 = 1 ns NVT 平衡后的结构（`../2026-11-22_ptp1b_system/*/equil.pdb`），
CV = C1 + C2（读数 / 诊断），偏置 = OPES_METAD(dwpd, rwpd)：σ 0.03 / 0.005 nm、barrier 50 kJ/mol、pace 500（1 ps）、310 K（σ、barrier 是 Claude 选的，未调）；
MOLINK 0.8.15，strict Sidecar，每段 500 步，2 fs，各 2,500,000 步 = 5 ns。两个作业同卡并行（Claude 自作主张，用户不满；以后串行）。

| | closed 起点 | open 起点 |
|---|---|---|
| 运行 | 正常结束，Sidecar 共等 39 s，0 重同步 | 正常结束，Sidecar 共等 57 s |
| 速度（两作业同卡） | 1,809 步/s | 1,784 步/s |
| OPES | 4,999 次沉积，压缩后 511 个 kernel，n_eff 434 | 4,999 次，770 个 kernel，n_eff 404 |
| 论文两态盒子 | closed 3.8%、open 0%、between 96%；盒子间跳转 0 | open 56%、closed 0%、between 44%；跳转 0 |
| dwpd 范围 | 前 1 ns 0.75–1.12 → 后 3 ns 1.06–1.68 nm | 0.84–1.93 nm |
| PDFG（D181-ψ / F182-φ 中位数） | 全程闭合型（+2.2…+2.8 / +1.0） | 0–4 ns 张开型（−0.4…0 / −1.5…−1.9）；**4–5 ns 翻成闭合型（+2.43 / +0.98），rwpd 降到 0.004** |

读法（Claude）：closed 起点在偏置下 WPD 距离被推开，但 PDFG 一直保持闭合型——对应论文说的"transient open"；open 起点在约 4 ns 时 PDFG 二面角翻到闭合型（论文里的关键开关），但 dwpd 仍在 1.1–1.6 nm，按论文盒子还不算进入闭合态。5 ns 太短，没有两态往返，不能算 ΔG。
