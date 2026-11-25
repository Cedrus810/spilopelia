# PTP1B：参考研究核对（1120-01）与 CV 清单（1120-03）设计稿（2026-11-22，施工前方案）

来由：用户 2026-11-22 "我们不是继续 那个PTP1B 的 CV 那些我们还没处理"、"继续往下走。。。。 还有哪些没做完"。
范围：1120-01 的论文核对记录 + 1120-03 的 CV 清单与状态判据。体系怎么建（1120-02）只列出受 CV 影响的决定。
通用能力已有（`docs/design_ptp1b_base.md`）：距离 / 组质心、torsion、contacts / coordination、RMSD / PATHMSD、嵌套 combine、trig、cvpath，TorchForce 与 MOLINK 两腿。

## 必读

| 文件 | 为什么读 |
|---|---|
| `TODOLIST.md` 1120-01 / 02 / 03 / 05 | 目标、复杂度阶梯 C0–C5、ΔG 约定 |
| `docs/physics_contract.md` §1（CV 约定）、§1.2（RMSD / PATHMSD）、§1.6（trig / cvpath） | 清单里每个 CV 的数学定义从这里来 |
| `docs/design_ptp1b_base.md` | 新 CV 类型、bench、opes_dg |

## 0. 用户原话

- 2026-11-20："R2 做了 然后 总而言之 你要把PTP1B 运行前 所有的 基础代码处理完"
- 2026-11-22："我们不是继续 那个PTP1B 的 CV 那些我们还没处理"
- 2026-11-22："继续往下走。。。。 还有哪些没做完"
- 2026-11-22（Claude 问"P1–P6 都按建议定吗"）："往下走就行了。。。我们到时候 设计比他复杂的cv就行了。然后  1120-07 消融要等大卡； - 1120-08 多 bias / 多 walker 合同 可以做了  都可以开干"

## 1. 参考研究核对（1120-01）

来源：Yeh, Izaguirre, Greisman, Willmore, Maragakis, Shaw, *A Conserved Local Structural Motif Controls the Kinetics of PTP1B Catalysis*, J. Chem. Inf. Model. 2023, 63(13), 4115–4124，DOI 10.1021/acs.jcim.3c00286，PMID 37378552，全文 PMC10336961（2026-11-22 经 PubMed 读取正文；**SI 没有读到**）。

| 项 | 论文原文给的 | 位置 |
|---|---|---|
| 起始结构 | 闭合 1SUG、张开 2CM2；两者都截到 2–284 号残基 | Methods "Long-Timescale MD" |
| 质子化 | 组氨酸 ε 质子化（HIE） | 同上 |
| 溶剂 / 离子 | TIP3P；NaCl 150 mM 中和；80 × 80 × 80 Å³ 盒子 | 同上 |
| 温度 | 310 K | 同上 |
| 力场 | Amber99SB*-ILDN；离子 Åqvist 参数；**对 SBL 加了主链二面角和氢键约束**（"as described previously"，引文 9，细节本文没写） | 同上 |
| 普通 MD | 张开 3 × 200 μs；闭合 6 × 200 μs + 40 × 20 μs；共 2.6 ms；闭合 → 张开 4 次，张开 → 闭合 0 次 | Methods、Results |
| WPD 距离 | D181-Cα 到 C215-Cα；"canonical" 闭合阈值 9.87 Å | Results、Fig. 1a |
| WPD loop RMSD | D181、F182 的 Cα、C、N 对 1SUG 的 RMSD（Results 写"backbone atoms"）；**叠合方式没写** | Results、Methods AWE |
| 提交判据（committor） | 闭合：距离 < 8.689 Å 且 RMSD < 0.269 Å；张开：距离 > 10.075 Å 且 RMSD > 0.590 Å | Methods "Committor" |
| PDFG 模型的 6 个二面角 | P180-ψ、D181-φ、D181-ψ、F182-φ、F182-ψ、G183-ψ；其中 P180-ψ、D181-ψ、F182-φ、G183-ψ 四个张成的空间里，过渡态与其他结构分开 | Results、Fig. 3、Fig. S4 |
| 其他重要特征 | Q266 侧链转子（闭合态与 G183 羰基氢键） | Discussion |
| AWE | walker 每轮 100.8 ps；距离 4 格 × RMSD 14 格，每格 20 walker | Methods AWE |
| ΔG(闭合 → 张开) | −2.6 ± 0.1 kcal/mol（3 个重复，各约 6 μs）；单条长轨迹 −2.66；第一次 MSM −2.3 | Results、Methods |
| NMR | −2.1 kcal/mol（引文 6，Whittier 等） | Results |
| 速率 | MFPT 闭合→张开 2.3 ± 0.3 ms、张开→闭合 170 ± 22 ms；CPMG k_open 890 ± 190、k_closed 22 ± 5 s⁻¹ | Results |
| 吞吐（ns/day） | 本文没报 | — |

PDB 核对（RCSB，2026-11-22）：1SUG 为 apo、1.95 Å、构建 1–321，坐标覆盖 2–299，α7 螺旋 285–296 有坐标；2CM2 为 1.5 Å、带 His₆ 标签（seq_id = 天然编号 + 6），坐标覆盖天然编号 0–283，**α7 没有坐标**。

ΔG 约定（TODOLIST）：ΔG = G_open − G_closed，与论文的 ΔG(closed → open) 同号。

## 2. CV 清单（1120-03，按复杂度阶梯）

编号用 PTP1B 天然编号（= 1SUG 作者编号）；具体原子序号在体系建好（1120-02）后由选择表达式生成并写进清单文件，不手填。

| 层 | CV | 定义（contract 里的 kind） | 来源 |
|---|---|---|---|
| C0 | 无 | 无偏 OpenMM | TODOLIST |
| C1 | `dwpd` | distance，D181-Cα — C215-Cα（nm） | 论文 |
| C1 | `rwpd` | rmsd，D181 / F182 的 N、CA、C 对 1SUG；叠合方式见 P2 | 论文 + P2 |
| C2 | 6 个 PDFG 二面角 | torsion：P180-ψ、D181-φ、D181-ψ、F182-φ、F182-ψ、G183-ψ | 论文 |
| C2 | 12 个周期嵌入 | trig：上面每个二面角的 cos、sin | design_ptp1b_base B1 |
| C2 | Q266 χ1、χ2（诊断） | torsion | 论文 Discussion |
| C3 | α3–α6、α6–α7、α3–α7 接触 | coordination（重原子，r0 与开关函数见 P4），α3 = 187–200、α6 = 264–281、α7 = 287–298（1SUG HELIX 记录给的是 187–201 / 263–282 / 285–296） | TODOLIST（用户 11-20 表） |
| C4 | 路径 | cvpath（s、z）：参数 = C2 的 4 个关键二面角（P180-ψ、D181-ψ、F182-φ、G183-ψ）+ dwpd；帧 = 闭合到张开的插值（P5） | 论文 Fig. S4 + B2 |
| C4 | 路径（笛卡尔） | pathmsd：WPD loop 177–185 + P loop 215–221 主链，帧来自 1SUG → 2CM2 线性插值 | TODOLIST C4 |
| C5 | 活性口袋水合 | hydration（口袋原子见 P6） | TODOLIST C5，后做 |

状态判据（1120-05 的 ΔG 两态）：直接用论文 committor 的盒子——闭合：dwpd < 0.8689 nm 且 rwpd < 0.0269 nm；张开：dwpd > 1.0075 nm 且 rwpd > 0.0590 nm；中间区域不计入任一态（opes_dg 的两个 `--state` 盒子正好表达这个）。

偏置用的低维坐标（1120-05 的比较）：基线 = (dwpd, rwpd)（论文 AWE 用的坐标）；候选 = PDFG 型（C4 cvpath 的 s、z，或两个二面角的嵌入）。

## 3. 要用户定的

| # | 问题 | 建议 |
|---|---|---|
| P1 | 构建范围：论文截 2–284（两个结构都没有 α7）；要 C3 的 α7 就得保留到 ~298，张开态起点 2CM2 没有 α7 坐标 | 主线照论文 2–284（能和论文比 ΔG）；α3–α6–α7 接触另做一组带 α7 的体系（从 1SUG 起，或给 2CM2 补模 α7），不进 ΔG 主比较 |
| P2 | rwpd 的叠合（论文没写） | ~~按核心叠合再算 loop 位移~~ **施工时改（2026-11-22）**：这样张开起点 0.54 nm，与论文亚 Å 阈值不符；论文说该量"measures a deformation within the loop"，改为 6 个原子自身最优叠合的 RMSD，晶体核对：1SUG 0 Å、2CM2 0.595 Å（论文张开阈值 0.590 Å） |
| P3 | 力场：Amber99SB*-ILDN 的 "*" 主链修正 OpenMM 自带力场里没有 | 用 OpenMM 自带 amber99sbildn（差 "*"），记为与论文的差异；或用户指定别的力场 |
| P4 | C3 接触的开关函数 | 沿用项目 coordination 默认（有理开关，r0 = 0.5 nm，nn = 6）；数量和唯一 pair 在体系建好后报告 |
| P5 | C4 cvpath 的帧 | 闭合 / 张开晶体结构的 PDFG 二面角与 dwpd 之间线性插值（二面角走最短弧），K = 10，λ 按相邻帧距离平方的倒数取 2.3 倍（PLUMED PATHMSD 的常用取法） |
| P6 | SBL 约束（论文引文 9 的做法，本文没写细节） | 先不加，记为差异；要加需要读引文 9 |

**进度（2026-11-22）**：体系建好（`experiments/2026-11-22_ptp1b_system/RESULTS.md`），清单生成并在 fulda 上逐层对拍（`experiments/2026-11-22_ptp1b_cv/RESULTS.md`）；没做短 MD 平衡和带 α7 的体系组。

## 4. 下一步（用户定了以后）

1. 1120-02：按 P1 / P3 / P6 建两个起点（OpenMM Modeller：加氢 HIE、溶剂、离子），冒烟（能量最小化 + 短 MD），存原子映射。
2. 清单文件 `experiments/<日期>_ptp1b_cv/manifest.yaml`：由选择表达式生成原子序号，记录每层原子数、唯一 pair、二面角数、帧数、输出维数；在两个起点上算一遍，核对状态判据能分开它们（1SUG 判为闭合、2CM2 判为张开）。
3. bench（B3）跑 C0–C4，opes_dg（B4）用第 2 节的状态盒子。

## 未确认（Claude 推断）

- α3 / α6 / α7 的残基范围取自通常写法（187–200 / 264–281 / 287–298），1SUG 的 HELIX 记录稍有出入（187–201 / 263–282 / 285–296）；论文本身没讲 α7。
- 2CM2 缺 α7 与"α7 在张开态无序"的文献说法一致，但没有查原始文献核对。
- 论文 SI 没读到；Fig. S4 的二面角范围、AWE 分格具体数值都在 SI 里。
