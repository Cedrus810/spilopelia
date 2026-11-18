# OPES_METAD_EXPLORE:设计方案(2026-11-18;OE1–OE5 已定,第一版已实现并通过 OE-V1–V3,§7)

**状态(2026-11-18):用户已定 OE1–OE5(全部按建议,见 §5);第一版已实现,OE-V1–V3 通过(§7;证据
`tests/_out/opes_explore/`、本机 yayoi 用 `experiments/2026-11-16_plumed_all` 便携构建做的 driver 对拍)。**
依据 `docs/method_roadmap.md` 的优先级(OPES_EXPLORE 第二项);
PBMetaD 第一波已验收(`docs/design_pbmetad.md` §8)。本稿只展开 EXPLORE。

**依据(已读):** PLUMED 2.10.1 `src/opes/OPESmetad.cpp`(EXPLORE 是同一个文件里模板参数 `mode::explore` 的第二实例,
:253/:299,注册名 `OPES_METAD_EXPLORE` :302;下文行号都指这个文件)+ 官方 doc-v2.10 页(2026-11-18 核对);
我们已实现的 OPES_METAD(`sidecar/methods/opes.py`、`PathBMetaD`、contract §5.1,决策 P1–P4)。
与 METAD/OPES 的时序、网格、非周期规则全部沿用 contract §5(D1、N1–N4),不再重复。

## 1. PLUMED 算的是什么(与 OPES_METAD 的差异)

**目标。** OPES_METAD 用带权 kernel 估计**无偏**分布 P(s),偏置压向均匀;EXPLORE 用**不带权** kernel 直接估计
**目标分布本身** p_WT(s) ∝ [P(s)]^(1/γ)(文档 :267–268;Invernizzi2022explore)。两者长期收敛到同一个偏置,
但 EXPLORE 的偏置可以大幅变化、更早探索;重加权估计通常收敛更慢(官方注明,验收时探索能力与 FES 误差分开看)。

| 量 | OPES_METAD(我们已实现) | EXPLORE | 行号 |
|---|---|---|---|
| prefactor | `bias_prefactor_ = 1 − 1/γ` | **`bias_prefactor_ = γ − 1`**;`BIASFACTOR=inf` 拒绝 | :399–400 / :401–405 |
| bias | V = prefactor·kT·log(prob/Zed + ε)(prob 估计 P) | **V = (γ−1)·kT·log(p_wt/Zed + ε)**,同一个 `calculate()`(:968),p_wt = Σ kernel / KDEnorm | :966–976 |
| 力 | −prefactor·kT/(prob/Zed+ε)·dprob/ds / Zed(平移核的导数,≠ −∂V/∂s——contract §5.1 的勘误同样适用) | 同一式子(:970–972),只是 prefactor 与 prob 的含义变了 | :970–972 |
| kernel 高度 | h = exp(V(s_b)/kT)·Π(σ0/σ)(加权) | **h = 1**(plain KDE,:1044)再乘 Π(σ0/σ)(:1100–1103);log_weight 仍算、仍写进 KERNELS 文件但不进高度 | :1012–1017、:1042–1045、:1100–1108 |
| KDEnorm | sum_weights_ | **counter_(沉积过的 kernel 数)** | :720、:812、:1043 |
| 用户 SIGMA | 原样 = σ0 | **×√γ 后才是 σ0**("target 的 σ 更宽":F_WT = F/γ → σ_target = σ_F·√γ) | :426–430 |
| ε | exp(−BARRIER/((1−1/γ)kT)) | exp(−BARRIER/((γ−1)kT))(同一行,prefactor 换了) | :437 |
| KERNEL_CUTOFF | √(2·BARRIER/((1−1/γ)kT)) | **√(2·BARRIER/kT)**(无 prefactor,"otherwise it is too small") | :446–450 |
| sum_weights₀ | ε^(1−1/γ) | ε^(γ−1)(同一行) | :441 |
| σ 自适应 | ADAPTIVE 方差除以 γ | 方差**不**除 γ(`factor = explore ? 1 : biasfactor_`,:1049) | :1049 |
| σ 重标定(非 FIXED_SIGMA) | σ0·(neff·(d+2)/4)^(−1/(4+d)) | 同式,但 size 用 **counter_** 而非 neff | :1081–1089 |
| rct | kT·log(sum_weights/counter)(仅参考,勿用于重加权) | 同式(:1036;sum_weights 在 EXPLORE 里仍按 exp(V/kT) 累加,:1032–1034,只为 rct/neff 输出) | :1036 |
| Zed | 全量和/delta-kernel 增量,prob 在 kernel 中心处的平均 | 同一套,只是 KDEnorm 换成 counter_ | :720–725、:812 |
| EXTRA_BIAS | 有 | **没有**(:515–521) | :515–521 |
| 其余 | 压缩/递归合并/FIXED_SIGMA/NO_ZED/SIGMA_MIN/COMPRESSION_THRESHOLD/WALKERS_MPI | 全部同一代码路径 | — |

** deposition 节奏与时序**与 OPES_METAD 完全一致(PACE、首步不沉积、D1),无新东西。

## 2. 我们怎么做(建议)

| 部分 | 做法 | 理由 |
|---|---|---|
| Sidecar 方法 | `method "opes_explore"`,**新文件** `sidecar/methods/opes_explore.py`:复用 opes.py 的 kernel 列表/压缩/Zed/表格机制,把上表 6 处差异做成参数(prefactor、高度、KDEnorm、SIGMA×√γ、ε、cutoff) | 差异是点状的,不值得复制整个类;但 EXPLORE 语义自成一体,独立成文件便于对拍(用户:施工代码单独成文件) |
| 规格 | kind `opes_explore`:必填 sigma(语义按 PLUMED:存用户值,内部 ×√γ,对拍时两边同口径)、barrier、pace、temperature;可选 biasfactor(> 1,inf 拒绝)、epsilon、kernel_cutoff、compression_threshold、sigma_min、no_zed、recursive_merge_off;**不做** ADAPTIVE(P1 先例)、NLIST、EXCLUDED_REGION、EXTRA_BIAS、CALC_WORK、多 walker(P2 先例) | 照 OPES P1/P2 的范围 |
| MD 端 | 路径 B 网格表,表名 `opesexplore_<bias>`;`TABLE_KINDS` 加 `opes_explore`,`PathBMetaD` 直接承载(它本来就是"单表宿主");D1/lag-1/协议零改动 | 与 opes 同构 |
| 状态 | kernel 列表(高度列存的是 Π(σ0/σ) 后的值,即 PLUMED KERNELS 的 height)+ counter、sum_weights、sum_weights²、Zed、σ0(已 ×√γ 的有效值) | 与 opes 相同,逐位续跑 |
| V_pb/rct/neff/nker | Sidecar 每 sample 计算,进日志;**rct 勿用于重加权**(官方口径) | 与 opes 同 |

**动的文件清单(施工时)**:新 `sidecar/methods/opes_explore.py`;热文件小改:`spec/bias.py`(kind + 校验,基本复用 `_init_opes` 换必填集)、`sidecar/methods/__init__.py`(注册)、`runtime/openmm_torchforce.py`(表名映射 + `PathBMetaD` 的 kind 集合)、`runtime/api.py`(method 映射)、`diagnostics/plumed_driver.py`(`opes_replay` 加 explore 开关)、`tests/opes/` 或新 `tests/opes_explore/`。热文件都是既有模式上加一个分支,和 PBMetaD 波的改法同级。

## 3. 做不到或会不一样的地方

1. **ADAPTIVE SIGMA 不做**(P1 先例;EXPLORE 的 adaptive 方差统计同样要每步 CV,我们只有段边界)。固定 SIGMA:用户给 σ_user,有效 σ0 = σ_user·√γ(PLUMED 语义,:429)。
2. **表插值 vs 直接求和**:contract §5.1 的既有量化逐条适用(EXPLORE 的 V 同样在 kernel cutoff 处有导数跳变)。
3. **PLUMED 的力 ≠ −∂V/∂s**:同一平移核问题,契约照抄 §5.1。
4. **重加权收敛更慢**(官方注明):PB-V4 类的 FES 验收要把"探索速度"和"重加权 FES 误差"分开报告,不能用 METAD 的收敛标尺。
5. 3 维上限、混合周期规则、非周期 clamp:与 opes 相同(联合网格)。

## 4. 验证计划

| 编号 | 内容 |
|---|---|
| OE-V1 | Sidecar vs `plumed driver --noatoms` OPES_METAD_EXPLORE 重放:kernel(中心/σ/高度=Π(σ0/σ)/logweight)、bias、rct、zed、neff、nker 逐帧;含压缩与递归合并序列;容差沿用 O-V1 的舍入界。注意 SIGMA 口径(×√γ) |
| OE-V2 | 表 vs kernel 直接求和(内部/边缘格子),表插值差量化 |
| OE-V3 | runner:strict == 本地 lag-1 参考逐位;崩溃续跑逐位;出网格干净停止 |
| OE-V4 | (长任务,跑前报计划)解析双阱上:探索速度(首次越障时间、p_WT 覆盖)与重加权 FES 误差分开报告;与同参数 OPES_METAD 对比探索行为 |
| 负对照 | 高度用 exp(V/kT)(退回 METAD 行为)、KDEnorm 用 sum_weights、prefactor 用 1−1/γ、σ 不乘 √γ —— 各自必须远超舍入界 |

## 5. 用户决定(2026-11-18,全部按建议)

| # | 问题 | 决定 |
|---|---|---|
| OE1 | kind/方法名 | kind `opes_explore`、method `opes_explore`、表名 `opesexplore_<bias>`;独立 spec 分支(错误信息清晰),不动 opes 的语义 |
| OE2 | SIGMA 口径 | 完全按 PLUMED:用户给 σ_user,实现内部 σ0 = σ_user·√γ;文档写明 |
| OE3 | 第一版范围 | 固定 SIGMA、单 walker、strict+async;选项集 = opes 现有 −(ADAPTIVE/NLIST/EXCLUDED_REGION/EXTRA_BIAS/CALC_WORK/inf) |
| OE4 | MD 表示 | 路径 B 表(用户网格),`PathBMetaD` 承载,D1 时序不变 |
| OE5 | 验证顺序 | OE-V1–V3 先行;OE-V4(FES/探索对比)长任务,跑前报计划 |

## 6. 不做

- ADAPTIVE SIGMA、NLIST、EXCLUDED_REGION、EXTRA_BIAS、CALC_WORK、多 walker、磁盘版 STATE 续跑(照旧 checkpoint)。
- BIASFACTOR=inf(EXPLORE 下 PLUMED 本身拒绝)。

## 7. 实现后修订(2026-11-18,依据源码与实测)

1. **落点。** 新 `sidecar/methods/opes_explore.py`(`OPESExploreMethod(OPESMethod)` 子类:常量换 explore 版、
   σ0 = user·√γ、`_deposit` 覆盖为 height=1 + KDEnorm=counter、`_reset`/`load` 的 kdenorm=counter;kernel/压缩/Zed/
   表机制全部继承);热文件小改:`spec/bias.py`(kind `opes_explore` + `_init_opes_explore`)、
   `sidecar/methods/__init__.py`、`runtime/openmm_torchforce.py`(method 映射、表名 `opesexplore_<bias>`、
   runner 方法元组)、`runtime/api.py`(映射)、`diagnostics/plumed_driver.py`(`opes_replay(explore=True)`)。
2. **【实测发现】PLUMED 的 EXPLORE 不带 FIXED_SIGMA 时是另一个算法**:每个 PACE 用 counter 做 σ 重标定
   σ = σ0·(counter·(d+2)/4)^(−1/(4+d))(:1081–1089),σ 收缩、height = Π(σ0/σ) 随之增长(p1 案例:PLUMED 的
   终态 σ 0.30 vs 我们固定 0.85)。v1 是固定 σ(OE3),所以 `opes_replay(explore=True)` **总是发 FIXED_SIGMA**;
   将来若做非固定 σ,重标定公式和 size=counter 在 §1 表里已录。
3. **OE-V1 证据(本机 yayoi,`plumed_all` 2026-11-16 构建,`plumed driver --noatoms` OPES_METAD_EXPLORE)**:
   6 用例(p1/p2 周期、np1/np2 非周期、bf10 覆盖 ε/cutoff/sigma_min/no_zed/recursive_merge_off、nocompress),
   中心/σ/高度逐位相同,logweight/V/dV/ds/rct/zed/neff ≤ 8.9e-15,nker 逐帧相同,合并决策逐个一致
   (最小 margin 1.6e-3,远大于舍入),终态 STATE 逐位;负对照 4 个(加权核、prefactor 1−1/γ、σ 不乘 √γ、
   hill 晚一拍)全部 >100× 界(实测 1e13× 量级)。
4. **OE-V2/V3 证据(Reference/CPU)**:表 vs 直接求和逐位;strict == 本地 lag-1 逐位(lag-0 反向对照在第一个
   kernel 后分叉);MD 崩溃续跑逐位;出网格干净停止;method mismatch 拒绝。回归:spec/api/metad/opes/pbmetad
   cpu 子集 100 passed。
5. **未做**:OE-V4(探索速度与重加权 FES 的对比,长任务,跑前报计划);181 上 `plumed4dev` 的正式重放跑
   (本机用 plumed_all 等价覆盖;`libmpi.so.40` 本机缺失,plumed4dev 按 run_matrix 约定 181 only)。
6. **收尾(2026-11-18,另一窗口接手;用户:"OPES_METAD_EXPLORE 做了一半")。** ① 181 上 `plumed4dev` 跑 `tests/opes_explore`:
   14 passed(含 OE-V1 重放),§7.5 的"181 正式重放"补上;② MOLINK 腿明确拒绝(**已被 7 取代**;`PathBMolink` 原来对 opes_explore 会 KeyError,
   `api.Job` 现在给出 OE4 的说明);③ ala2 CUDA 经 api.Job 冒烟(含续跑)通过,kernel 高度 1.0、σ = 0.15·√γ = 0.5202;
   ④ contract §5.1c、STATUS、VALIDATION、项目 CLAUDE.md、路线图登记。证据 `experiments/2026-11-18_opes_explore/RESULTS.md`。
7. **MOLINK 腿(2026-11-18;用户:"没 大gpu 可以给你 用 你就简单对拍 一下就行了 … 主要是整体先施工好")。** `PathBMolink` 现在承载
   opes_explore:与 PathBMetaD 共用 `_init_table_spec` / `_clamp_limits`,表由 MOLINK 模块求值(K2 (a) 样条);`api.Job` 不再拒绝。
   181 证据:DoubleWell2D 上 strict 运行 MD 崩溃续跑逐位、终表 vs TorchForce 腿 E 1.4e-6 / F 1.0e-5(界 4.1e-6 / 3.1e-5);ala2 2D φ/ψ
   经 api.Job(`force_backend: molink`)冒烟含续跑通过。OE4 的"PathBMetaD 承载"扩为"PathBMetaD 或 PathBMolink"。
   证据 `experiments/2026-11-18_molink_new_tables/RESULTS.md`。5090 计时、OE-V4 未做。
