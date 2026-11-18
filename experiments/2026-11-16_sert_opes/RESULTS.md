# SERT + 阿米替林 二维 OPES：MOLINK 腿 vs PLUMED 腿（2026-11-16，冒烟阶段）

用户原话（2026-11-16，逐字）："你看看我 /home/ruigengji/OuterUS 里面的 大体系 借来一个 跑 opes 然后呢"；
"你太小了 的体系 10 μs 无偏 MD 的 ΔG_fold 和 F(RMSD) 其实是卡gpu 的"；"可以  然后 你用传统的 plumed  一个  不传统的 一个 （"；
"那就是给他补上 。。。补上all"（PLUMED 全模块构建，`../2026-11-16_plumed_all/`）。用途：论文 §3.6 / Figure 4 的应用候选（体系选择仍以用户为准）。

## 设置（`sert_case.py`）

- 体系、CV、OPES 参数照搬 OuterUS 第一轮（`/home/ruigengji/OuterUS/experiments/2026-11-08_opes/ami_opes.py`，只读借用）：
  SERT + AMI 1Na 结合态，**111,510 个原子**（`System.getNumParticles()`；Claude 之前在对话里说的 223,023 是 grep 数重了，错），
  NPT（MC 压浴）+ 配体–口袋平底约束；CV = Leu434 d(N, CG) × 配体水合数（33,781 个水 O × 21 个配体重原子）；
  OPES_METAD σ [0.008, 1.0]、barrier 20、pace 500、300 K。起点 H = rep7 第 211 帧，L = rep1 第 139 帧。
- 我们（`sert_ours.py`）：`api.Job`，`force_backend: molink`（`build/molink` 0.8.6 + molink np-20261110T155946）+ `hydration_neighbor_list: true`，strict Sidecar `opes`，网格表。
- PLUMED（`sert_plumed.py`）：同一 `build()`、同积分器 / 种子；openmm-plumed + PLUMED 2.10.1 全模块构建；水合数用矩阵 action 拼
  （`../2026-11-10_molink_hydration/hyd_plumed.py`，11-10 对拍过）；OPES_METAD 直接对 kernel 求和（不用网格，已知差异 contract §5.1）。
  续跑：每 chunk 步在步数 n 处 `getState` 触发 PLUMED update(n) 并写 STATE，再存 `STATE.n` + `ckpt.n.chk`，`progress.json` 原子切换；
  重启时 PLUMED 的 `isFirstStep_` 跳过第一次 update，所以 kernel n 不会沉积两次（`OPESmetad.cpp:982`）。

## 冒烟（183 = kasuga02，RTX 2080 Ti + Xeon Gold 6138；2080 Ti 的数只作量级，不作性能结论）

| 腿 | 结果 | 速度 |
|---|---|---|
| MOLINK（`smoke_183/molink_H.log`） | 0 → 3000 步，再用同一条命令续跑到 5000 步：通过（Sidecar 从 step 3000 恢复，bias version 5 → 9） | 366–446 步/秒 ≈ 2.5 ms/步（约 69 ns/天） |
| PLUMED，8 线程（`smoke_183/plumed_H.log`） | 0 → 3000 步，再续跑到 5000 步：通过。KERNELS 时间：首段 t = 1–6 ps（第 500–3000 步，第 0 步按 isFirstStep_ 不沉积），续跑段 t = 7–10，无重复、无缺口；日志 "Restarting simulation … restarting from STATE.3000" | **299–303 ms/步**（5 块，`timing.jsonl`；约 0.57 ns/天） |
| TorchForce（`smoke_183/torch_H.log`） | 0 → 3000 → 续跑 5000：通过 | 184–245 步/秒（与 PLUMED 冒烟同卡并行，偏慢） |

- PLUMED 续跑时虽然日志写 "files will be appended"，首段的 COLVAR / KERNELS 仍被改名为 `bck.0.*`、新段写进新文件：分析要把 `bck.*.X` 与 `X` 按时间拼接（同一时间保留最后一行）。

- 起点 H 的 CV（我们这边 colvar）：dleu 0.29–0.31 nm（g−），nw 3–4，和 OuterUS H 起点"干"一致。
- 前两次 MOLINK 冒烟失败是我写错原子数断言（`smoke_183/molink_H_fail{1,2}.log`），改后通过。
- PLUMED 每步慢的原因没查（候选：矩阵 action 存满 33,781 × 21 的稠密矩阵、CUSTOM 用 lepton 逐元素求值；每步 11 万原子坐标进 PLUMED）。【未核实】

## 三条腿各 1 ns，同一张卡（2026-11-16 15:47 在 fulda 启动，PID 1231455；用户："实在不行我们 真跑 … 跑跑跑"）

用户 2026-11-16："公平起见。。。 就要大家一人都要 1ns"；"不是不行。。。 但是等我那面节点跑完东西丢pbs上吧"；"留着  ② TorchForce"。
- `run_1ns.sh <子目录>`：同一节点、同一张卡依次 MOLINK（+ 邻居表）→ TorchForce → openmm-plumed（16 线程），起点 H，各 500,000 步；
  重新执行即续跑、跑完的腿跳过。PBS：`pbs_sert_1ns.zsh`（按模板，HOST 待填），输出 `run_<节点名>/`。
- 耗时依据（183 冒烟）：MOLINK 2.5 ms/步 → 约 21 分钟；TorchForce 约 4 ms/步（与 PLUMED 冒烟同卡）→ 约 35 分钟；
  PLUMED 300 ms/步（8 线程）→ 约 42 小时，PBS 节点上的 CPU 速度不知道。default 队列 72 h 不够时重交同一脚本续跑。
- 1 ns 的 OPES 不收敛：这一轮只比同卡速度，Leu434 ΔF 要另跑 MOLINK 长生产。

## fulda 上 PLUMED 腿的速度（2026-11-16 15:18–15:24；用户："fulda PLUMED 到底多块 你看看 我心里有个数"）

`probe_fulda_plumed.sh`：起点 H，1000 步（2 块 × 500），PLUMED 16 线程，RTX 5090 + Core Ultra 9 285K；开始时 fulda load 0.00、GPU 无进程。
**95.3 / 96.0 ms/步**（`probe_fulda/plumed_H_t16/timing.jsonl`）≈ 1.8 ns/天；1 ns ≈ 13 小时。比 183（8 线程，300 ms/步）快约 3.1 倍。
只测了 16 线程、一个起点、两块；跑完无残留进程。

启动核实（15:48）：`run_fulda/molink.log` 第 10,000 / 20,000 步 1508 / 1531 步/秒（≈ 0.66 ms/步，约 263 ns/天，MOLINK 腿开头两块）。

普通 MD 速度（用户 2026-11-16："加一个 正常 md 运行速度"）：`sert_base.py`（同一 `build()`、积分器、种子、起点 H，无 CV / bias / Sidecar），
183 冒烟 1.60 / 1.64 ms/步（2080 Ti，`smoke_183/base_H/`）。fulda：`run_base_after.sh`（PID 1232865）等 run_1ns.sh（PID 1231455）结束后跑 1 ns，
免得和三条计时腿同卡并行；输出 `run_fulda/base_H/`。

进度（16:16 核对）：MOLINK 15:53:43 完成（run_s 383.7 s）；TorchForce 16:06:12 完成（run_s 686.1 s）；PLUMED 第 1 块 5000 步 95.7 ms/步
（`run_fulda/plumed_H/timing.jsonl`），外推剩 495,000 步约 13.2 h → 约 11-17 05:30 结束，之后 base 1 ns 几分钟。
外推假设每步不变；OPES kernel 数增加后 PLUMED 每步会不会变慢没测。断了在 fulda 上重跑 `bash experiments/2026-11-16_sert_opes/run_1ns.sh run_fulda` 续跑（base 的等待脚本要另起）。

**计时干扰（cc-mace-b3 窗口 16:18 来信告知，Claude 转述，时间是对方给的）**：fulda 上 16:08–16:18 有该窗口的 CPU / GPU 任务（16:13:52–16:14:40 约 20 线程 + GPU 等）。
PLUMED 腿第 1 块（16:07:55–16:15:54）和第 2 块（16:15:54 起约 8 分钟）与之重叠，**统计时丢掉，从第 3 块算起**。MOLINK（15:47–15:53）、
TorchForce（15:53:43–16:06:12）按对方给的时间不重叠。对方说用户已禁止 CC-MACE 再上 fulda。

## 结果：同卡 1 ns（fulda，RTX 5090 + Core Ultra 9 285K，CUDA mixed，起点 H；2026-11-16 15:47 → 11-17 05:38）

`compare_1ns.py` → `run_fulda/compare_1ns.json`。块 = MOLINK / TorchForce 每 10,000 步的进度行；PLUMED 每 5,000 步（丢第 1–2 块，干扰见上）；base 每 10,000 步。

| 腿 | 块数 | ms/步 中位 [最小, 最大] | ns/天 | 比 base 多 | 相对 MOLINK | 整次 ms/步 |
|---|---|---|---|---|---|---|
| 普通 MD（base） | 50 | 0.515 [0.511, 0.525] | 335 | — | 0.76× | 0.515 |
| **MOLINK + 邻居表** | 50 | **0.679** [0.646, 0.700] | **254** | **+0.164** | 1 | 0.767 |
| TorchForce | 50 | 1.278 [1.277, 1.290] | 135 | +0.763 | 1.88× | 1.372 |
| openmm-plumed 16 线程 | 98 | 96.2 [95.5, 97.2] | 1.8 | +95.7 | 142× | 96.3 |

- 口径：MOLINK / TorchForce 的块含 Sidecar 等待、换表、后台 checkpoint（= 11-07 的"循环"口径）；PLUMED / base 的块只有积分循环（PLUMED 的 OPES 在 PLUMED 内部）。
  "整次" = run_s / 500,000：api.Job 含最小化、Sidecar 启动；PLUMED / base 不含建体系。
- PLUMED 每步从头到尾 95.5–97.2 ms，1000 个左右 kernel 积累后没有变慢。
- 每条腿各一次、一个起点；1 ns 的 OPES 不收敛，这里只比速度。MOLINK 用邻居表，TorchForce 算全部 7.1e5 对（各自的生产配置）。
- 进程：fulda 上 run_1ns.sh（1231455）、等待脚本（1232865）都已结束，11-17 08:42 核对无残留。

## MOLINK 生产（2026-11-17 08:51 在 fulda 启动，PID 1301456；用户："那就跑"）

`run_prod.sh`：MOLINK + 邻居表，起点 H、L 依次各 50 ns（25,000,000 步，= OuterUS 第一轮的长度），输出 `prod_fulda/`。目的：Leu434 ΔF(trans − g−)
对 OuterUS TorchForce 两条（+3.23 / +2.42 kT，最终偏置重加权）。启动核实：08:52 第 10,000–30,000 步 1464–1525 步/秒。
预计：1 ns 测得整次 0.767 ms/步 → 每条约 5.3 h，两条约 10.7 h，约 11-17 19:30 结束。重跑同一命令续跑。

## H 起点 50 ns：Leu434 ΔF 和 OuterUS 不一致（2026-11-17，`analyze_prod.py H` → `analyze_prod_H.log`；用户："可以 试试"）

量：ΔF(trans − g−)，分界 dleu 0.355 nm（OuterUS 第一轮的设置），两边用同一个函数（OuterUS `opes_row.analyze`，只读导入）。

| H 起点，50 ns | kernel 数 | 转换数 | 加偏置帧 trans 占比 | ΔF 重加权（丢前 20%） | 4 块 | ΔF 偏置估 |
|---|---|---|---|---|---|---|
| MOLINK（本轮） | 869 | 351 | 0.55 | **−1.97 kT** | −2.08 / −2.46 / −2.62 / −1.18 | −1.37 |
| TorchForce（OuterUS r1） | 1161 | 622 | 0.20 | **+3.23 kT** | +3.93 / +5.08 / +1.08 / +8.01 | +1.48 |

- 符号相反，差约 5 kT；OuterUS 那条自己的 4 块就在 +1 到 +8 之间摆。
- 1 ns 同卡对比（同起点、同种子）也是同一方向：trans 占比 MOLINK 0.277、TorchForce 0.044（各一次，统计不足）。
- 第 0 步（最小化后）两条的 dleu 已不同：0.3077 vs 0.3122 nm。

## 未确认（Claude 推断）

- 候选原因：① 统计（单条 50 ns，OuterUS 块间差 7 kT）；② 两条腿在这个配置下施加的偏置不一样（OPES 二维非方形表 120 × 160、hydration 邻居表、11 万原子），
  MOLINK 的非方形二维 MetaD 表在 tests/molink 里对 TorchForce 测过，OPES 表 + hydration 邻居表 + 这个体系没有直接对拍；③ 11-08 之后 openmm-ES 代码变化。都没查。
- 能区分 ② 的检查：同一组坐标、同一张最终表，MOLINK 腿和 TorchForce 腿的偏置能量 / 力逐项比（183 上几分钟）。

**L 中断（2026-11-17 18:52，第 12,700,000 步）**：后台写 checkpoint 时 `checkpoint_12700000.chk.tmp → .chk` 的改名报 FileNotFoundError，
runner 按设计报错退出（"the previous checkpoint … is intact (resume from it)"），run_prod.sh 随之退出（progress.txt 只有 H done）。
当时 NFS 极慢（181 直读 2.7 kB/s；fulda 上对该目录 `ls` 30 s 超时）。原因推断为 NFS 异常【未核实】。中断前 L 速度已从 ~1500 降到 697 步/秒。
续跑：NFS 恢复后在 fulda 上重跑 `bash experiments/2026-11-16_sert_opes/run_prod.sh`（H 已完成会直接结束，L 从上一个 checkpoint 接着跑）。
**L 在 fulda 本地盘续跑（2026-11-17 19:19，PID 1345536；用户："继续继续"）**：`run_L_local.sh` 把 `prod_fulda/molink_L`（约 60 MB）拷到
`/home/cyanus/openmm-ES_local/sert_opes/molink_L`（fulda 本地 xfs），在那里续跑；日志 `…/sert_opes/L_local.log`。
19:25:57 从 checkpoint_12690000 恢复（state.json 指向的那个；12700000 那份没用），Sidecar 从 step 12690000 / seq 52030 恢复；
19:26 第 12.70–12.72M 步 1209–1410 步/秒。跑完后把本地目录拷回项目（脚本头注释里的命令），再做 H / L 分析。

## H + L 生产完成后的 ΔF（2026-11-17 晚，`analyze_prod.py H L` → `analyze_prod_HL.log`）

L：fulda 本地盘续跑 21:41:29 到 25,000,000 步（run_s 8411 s，约 1520 步/秒）；拷回 `prod_fulda/molink_L_local/`，逐文件 cmp + `diff -rq` 与本地相同。

| 起点 | 腿 | kernel | 转换 | ΔF(trans − g−) 重加权 | 4 块 | 偏置估 |
|---|---|---|---|---|---|---|
| H | MOLINK | 869 | 351 | −1.97 | −2.08 / −2.46 / −2.62 / −1.18 | −1.37 |
| H | TorchForce（OuterUS r1） | 1161 | 622 | +3.23 | +3.93 / +5.08 / +1.08 / +8.01 | +1.48 |
| L | MOLINK | 1773 | 253 | +0.33 | +8.81 / −0.85 / −2.98 / +5.49 | −0.23 |
| L | TorchForce（OuterUS r1） | 1330 | 229 | +2.42 | +3.23 / +4.90 / +7.26 / +0.96 | +0.56 |

- 三条的块间差 4–12 kT，我们 H 与 L 之间也差 2.3 kT：单条 50 ns 的 ΔF 没收敛，不能用来判断两条腿谁对。偏置估我们两条都比 OuterUS 低 1–3 kT，统计还是系统差分不开。
- 用户 2026-11-17 确认（"只要采样能工作？" → Claude：还要偏置算对 → 用户："对"）：论文用法 = 采样起作用（两条腿转换数同一量级）+ 偏置对拍 + 同卡速度；不主张收敛的 ΔF。
- 偏置对拍 `parity_bias.py` 在 181 上重跑中。

## 未确认（Claude 推断）

- ΔF 不收敛的原因推断为正交慢自由度（OuterUS 结论：Ser438 χ1 + 配体位置，在第一轮里各起点锁死）没进 CV；没在本轮轨迹上核对 Ser438。

## 偏置对拍：MOLINK 腿 = TorchForce 腿（2026-11-17 晚，181 2080 Ti，`parity_bias.py` → `parity_bias.log` / `parity_bias.json`）

同一 System、同一 CV / OPES 规格、H 生产最终表（869 kernel，V ∈ [−20.0, 7.7] kJ/mol，121 × 161 节点）、9 帧完整体系坐标（rep7 / rep1 预平衡；
dleu 0.295–0.387 nm，两态都有；nw 1.0–6.6）。偏置组能量 −19.0 到 +2.8 kJ/mol。参考 TorchForce double；界 = 3 ×（TorchForce mixed vs double）+ 1e3 eps64。

| 腿 | ΔE 最大（kJ/mol） | ΔF 最大（kJ/mol/nm） | 界内 |
|---|---|---|---|
| TorchForce mixed（噪声尺度） | 1.12e-5 | 2.51e-3 | 界 = 3.4e-5 / 7.5e-3 |
| MOLINK mixed，邻居表开 | 9.5e-6 | 2.2e-3 | 是 |
| MOLINK mixed，邻居表关 | 9.5e-6 | 2.2e-3 | 是 |
| MOLINK double，邻居表开 | 2.4e-14 | 1.4e-5（MOLINK 输出 float32 力） | 是 |

结论：在这个配置上两条腿施加的 OPES 偏置在数值噪声内相同；邻居表开 / 关一致。H / L ΔF 与 OuterUS 的差异不来自偏置实现（没覆盖 nw > 6.6 的帧）。
第一次运行在最后打印时因 Claude 写错的索引崩溃（结果未存），修后重跑。

## 二维图（`plot_fes2d.py` → `fes2d_HL.png` / `.pdf`）

两起点各一张：dleu × nw 上采到的格子与 OPES 偏置估 F（kT）。Leu434 g− / trans 两态两条都采到；nw：H 只到约 8，L 0–19。H 一直偏干。
