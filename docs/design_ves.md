# VES_LINEAR_EXPANSION:设计方案(2026-11-18;V1–V6 由 Claude 拟定(用户授权),§7 审阅修订)

**状态(2026-11-18):用户:"你看看 如果设计不合理  拟定 给你handoff了"——Claude 对照 PLUMED 源码审阅本稿,§7 列出改动,V1–V6 按 §5 拟定(全部 = 建议 + §7 的修订)。** 依据 `docs/method_roadmap.md`(VES 第三项);PBMetaD 第一波已验收。
VES 是四项里 sidecar 侧工程量最大的(基函数 + 目标分布 + 优化器三件套),但 **MD 端零新力学**——偏置最终就是一张 V(s) 表。

**依据(已读):** PLUMED 2.10.1 `src/ves/`:`LinearBasisSetExpansion.cpp`(:388–452 求 bias/力;:567–622 目标平均;
:268–287 FES 重建;:602–622 积分权重)、`VesBias.cpp`(:409–458 梯度/协方差;:492–522 在线平均;:706–741 截断)、
`Optimizer.cpp`(:998–1066 主循环)、`Opt_BachAveragedSGD.cpp`(:275–297 averaged SGD)、`BasisFunctions.{h,cpp}`、
`BF_Legendre.cpp`、`BF_Fourier.cpp`、`TD_Uniform.cpp`、`TD_WellTempered.cpp`、`TargetDistribution.cpp`、
`GridIntegrationWeights.cpp`;官方 doc-v2.10 页(2026-11-18 核对);时序/网格/表规则沿用 contract §5。

## 1. PLUMED 算的是什么

**偏置。** V(s;α) = Σ_i α_i·f_i(s),f_i 是各维一维基函数的乘积(多指标 i = (i₁,…,i_d),V = Σ α_{i₁i₂} f_{i₁}(s₁) f_{i₂}(s₂),
VesLinearExpansion.cpp:49–53)。与自由能的关系:V(s) = −F(s) − (1/β)·log p(s),p 是目标分布(:60)。

**力。** F_k = −∂V/∂s_k = −Σ_i α_i·(∂f_i(s_k)/∂s_k)·Π_{l≠k} f_{i_l}(s_l)(LinearBasisSetExpansion.cpp:431–443;
链式区间导数已含在 bf_derivs 里)。**没有网格插值:MD 每一步的偏置都由系数解析求出。**

**目标与梯度。** 每一步累积 ⟨f⟩_π(偏置仿真的在线平均,VesBias.cpp:492–522;`VesLinearExpansion::update` 每步调用);
每次系数更新(VesBias.cpp:409–458):
- **∇Ω = ⟨f⟩_p − ⟨f⟩_π**(目标平均 − 仿真平均;**梯度里没有 β**,VesBias.cpp:422);
- Hessian = **β·Cov_π(f,f)**(对角,除非 FULL_HESSIAN;:423–424);
- ⟨f⟩_p 在网格上算:⟨f_i⟩_p = Σ_l w_l·p(s_l)·f_i(s_l),w = 梯形积分权重(内部 dx,端点 0.5·dx;GridIntegrationWeights.cpp:33–103);
  **常数项(第 0 个基函数)的目标平均强制 = f₀ 的精确值 1**,不用网格和(:620);
- 平均累积器和计数器每次更新后清零(:454–456)。

**优化器 OPT_AVERAGED_SGD(Opt_BachAveragedSGD.cpp:275–297)。** 第 n 次迭代(n 从 0):
- α_aux ← α_aux − μ·mask·(∇Ω(ᾱ) + H(ᾱ)·(α_aux − ᾱ))(H 对角);
- ᾱ ← ᾱ + (1/(n+1))·(α_aux − ᾱ)(平均系数;可选 EXP_DECAYING_AVER τ:稳态后 1/τ);
- **MD 看到的是 ᾱ**(平均后的系数;α_aux 只活在优化器里)。
STRIDE = 多少 MD 步更新一次系数;STEPSIZE = μ(固定)。

**基函数。** 区间 [MINIMUM, MAXIMUM] 映射到各自内禀区间,argT = (arg − mean)·(内禀长度/(b−a));区间外 `inside_range=false`
(导数清零;值仍是边界处的,BasisFunctions.h:316–328):
- **BF_LEGENDRE**:N+1 个,P₀=1、P₁=argT、递推 P_{i+1} = ((2i+1)/(i+1))·argT·P_i − (i/(i+1))·P_{i−1};非周期;SCALED 选项
  乘 √(i+0.5) 正交化(BF_Legendre.cpp:131–164)。
- **BF_FOURIER**:2N+1 个,序 [1, cos(s), sin(s), cos(2s), sin(2s), …],内禀区间 [−π,π],周期;波数按区间缩放
  (BF_Fourier.cpp:116–137)。**CV 周期性必须与基函数一致**(VesLinearExpansion.cpp:359–365)。
- 均匀目标下 ⟨f_i⟩_p 解析已知(全 0 除常数项)——不用网格(LinearBasisSetExpansion.cpp:518–535)。

**目标分布。**
- **TD_UNIFORM**:p=1 于 [MINIMA,MAXIMA] 内;边界外 σ>0 时高斯衰减、σ=0 时硬 0(TD_Uniform.cpp:283–308)。
- **TD_WELLTEMPERED**(动态):每次目标更新(每 TARGETDIST_STRIDE 次**系数迭代**,Optimizer.cpp:1030–1036):
  F 网格 = −V(ᾱ) + kT·(−log p) 网格、min 归零(LinearBasisSetExpansion.cpp:268–287);log p 网格 = (β/γ)·F,即
  p ∝ e^{−(β/γ)F},梯形权重归一(TD_WellTempered.cpp:145–159)。注意 PLUMED 的 "log_targetdist" 网格存的是 **−log p**(min 归零)。
- 网格:GRID_BINS 默认每维 100;非周期维 nbin+1 个点、dx=(max−min)/nbin(与我们的 PlumedGrid 同构)。

**其它。** c(t) = (1/β)·log Σ_l w_l·p_l·e^{βV_l}(:648–661,参考值);BIAS_CUTOFF(Fermi 开关截断,动态目标路径)——建议不做;
重启状态 = ᾱ + α_aux + 迭代计数 + (动态目标的 −log p 网格)(Optimizer.cpp:347–380、:776–784)。

## 2. 我们怎么做(建议)

| 部分 | 做法 | 理由 |
|---|---|---|
| Sidecar 方法 | `method "ves"`,**新文件** `sidecar/methods/ves.py`:基函数、目标分布、averaged SGD、在线平均、FES/log-p 网格全在 sidecar;numpy + math | VES 的全部状态都在 sidecar |
| MD 端 | **零新力学**:sidecar 在用户网格节点上算 V(s) = Σ ᾱ_i f_i(s),作为一张表提交(表名 `ves_<bias>`),D1/lag-1 与 MetaD 相同。2D 用乘积结构分块算(F1·A·F2ᵀ),不做 nodes×ncoeffs 全积 | 表通道现成;乘积形式避免 O(nodes×coeffs) |
| 时序 | 系数更新 = update 边界(STRIDE = segment_steps × update_stride);目标分布更新 = 每 TARGETDIST_STRIDE 次**系数迭代**;新运行首边界不更新系数(PLUMED 第一步跳过) | 照 D1/§5 模式 |
| 状态 | ᾱ、α_aux、迭代计数、aver 计数器、(WT 的 −log p 网格或其参数)进 checkpoint;**不做 COEFFS 文件 IO**(静态偏置靠 checkpoint 续跑) | 与 MetaD/OPES 同构,逐位续跑 |
| 规格 | kind `ves`:per-CV `basis`(legendre | fourier)、`order`、`basis_min`/`basis_max`(周期 CV 必 fourier 且 [−π,π],与 BF 周期性一致性检查 :359–365)、`grid_bin`;标量 `pace`(= segment_steps × update_stride,系数更新间隔)、`target`(uniform | welltempered)、`biasfactor`(WT 必给 >1)、`targetdist_stride`(WT 必给,单位 = 系数迭代次数)、`stepsize`、`temperature`(**【§7 修订】pace 与 targetdist_stride 原稿漏列**);**full_hessian、bias_cutoff、exp_decaying_aver、SCALED 不做** | v1 最小面 |
| ⟨f⟩_π 的口径 | **我们在段边界累积**(每 boundary 一个样本),PLUMED 每步累积——不同估计量,语义声明同 eABF ②-a(contract 的写法) | 架构限制,§3.1 |

**动的文件清单(施工时)**:新 `sidecar/methods/ves.py`;热文件小改:`spec/bias.py`(kind + 校验)、
`sidecar/methods/__init__.py`(注册)、`runtime/openmm_torchforce.py`(表名 + kind 集合)、`runtime/api.py`(映射)、
`diagnostics/plumed_driver.py`(新 `ves_replay`)、新 `tests/ves/`。

## 3. 做不到或会不一样的地方

1. **⟨f⟩_π 是子采样估计**:PLUMED 每步累积,我们每个段边界累积;系数历史和 PLUMED 不是同一个(与 eABF 的声明相同)。
   对拍时给 driver 喂**同一串边界样本**(`--trajectory-stride` = segment_steps,OPT 的 STRIDE 对齐),两边用同一批样本,
   系数可对到舍入级——这是 VE-V1 的做法。
2. **基函数区间外的 CV**:PLUMED clamp 到内禀区间、导数清零;MD 表端 clamp(N1)口径一致,两边同规则。
3. **FES/重加权**:V 是解析和,表插值差随网格加密消失(没有 kernel 截断跳变的问题);c(t) 仅参考。
4. **BF 只有 Legendre/Fourier、TD 只有 uniform/welltempered、优化器只有 averaged SGD**:其余 BF_*/TD_*/OPT_*(Chebyshev、
   Gaussians、Adam、RSMD、multicanonical、grid 目标……)不在 v1(§6);接口按可扩展设计(基函数/目标各自一个小类)。
5. 2D 乘积基:系数个数 = (N₁+1 或 2N₁+1)×(N₂+1 或 2N₂+1),order 大时系数多;表重算用乘积结构,sidecar 侧无压力。
6. **TD_WELLTEMPERED 的迭代语义**:F 网格由 ᾱ 和上一版 p 重建,收敛到 F = −V/(1−1/γ);迭代在 sidecar 内闭路,不涉 MD 时序新约定。

## 4. 验证计划

| 编号 | 内容 |
|---|---|
| VE-V1 | Sidecar vs `plumed driver --noatoms` VES_LINEAR_EXPANSION + BF/TD/OPT_AVERAGED_SGD 重放:同一串边界样本喂两边,逐次迭代对 ᾱ、α_aux、∇Ω、⟨f⟩_π、⟨f⟩_p、bias、fes、(WT 的 −log p 网格);用例:1D Legendre/uniform、1D Fourier/uniform(周期)、1D Legendre/WT、2D mixed(四×勒让德)/WT;负对照:梯度符号反、无 ᾱ 平均(直接用 α_aux)、Hessian 丢 β、常数项平均用网格和(≈1 但非精确 1) |
| VE-V2 | 表 vs 解析:随机 CV 点上 V 表(样条)与 Σ ᾱ_i f_i 解析值差(内部/边缘格子),力的样条导数 vs 解析导数 |
| VE-V3 | runner:strict == 本地 lag-1 参考逐位;崩溃续跑逐位(含动态目标的网格);出网格干净停止 |
| VE-V4 | (长任务,跑前报计划)解析双阱:VES(uniform 与 WT)收敛的 FES vs 精确解;系数收敛轨迹 |
| 回归 | spec/api 全量 + metad/opes/pbmetad 不受影响的用例 |

## 5. 决定(2026-11-18;用户授权 Claude 拟定:"你看看 如果设计不合理  拟定 给你handoff了")

| # | 问题 | 决定(Claude 拟定,= 原建议 + §7) |
|---|---|---|
| V1 | kind/方法名 | kind `ves`、method `ves`、表名 `ves_<bias>`(= PLUMED VES_LINEAR_EXPANSION;文档写明) |
| V2 | 基函数 | v1 只 BF_LEGENDRE(非周期)+ BF_FOURIER(周期),SCALED 不做;per-CV 指定 |
| V3 | 目标分布 | v1 只 TD_UNIFORM + TD_WELLTEMPERED(biasfactor 必给);TD 的 MINIMA/MAXIMA 用基函数区间,不做自定义边界 |
| V4 | 优化器 | v1 只 OPT_AVERAGED_SGD(STEPsize 必给,mask/EXP_DECAYING_AVER 不做) |
| V5 | 维度与阶数 | 1D 先行,2D 乘积其次;order 无硬上限,文档写明系数个数 = Π(每维基函数数) |
| V6 | 验证顺序 | VE-V1–V3 先行;VE-V4 长任务,跑前报计划 |

## 6. 不做

- BF_CHEBYSHEV/CUBICBSPLINES/GAUSSIANS/WAVELETS/CUSTOM/COMBINED;TD_CHI/MULTICANONICAL/GRID/CUSTOM/…;
  OPT_ADAM/ROBBINSMONRO/BACH其余;FULL_HESSIAN;BIAS_CUTOFF(+Fermi λ);COEFFS 文件读写(静态偏置);
  PROJ_ARG 投影输出;多 walker(PLUMED 的 VES 多 walker 语义待 PB4 波一起看);每步更新(②-b)。

## 7. 审阅修订(2026-11-18,Claude;依据 PLUMED 2.10.1 `src/ves/` 源码)

原稿备份 `experiments/2026-11-18_ves/design_ves.before_claude_review_20261118.md`。核对后成立的部分不动(梯度 = ⟨f⟩_p − ⟨f⟩_π 无 β,
VesBias.cpp:422;Hessian = β·Cov,默认对角,:423–424;averaged SGD 两行更新,Opt_BachAveragedSGD.cpp:282–284,先用旧 ᾱ 更新 α_aux、
再 ᾱ += (α_aux − ᾱ)/(n+1);首步不更新,Optimizer.cpp:999/:1064;TD_WELLTEMPERED 每 TARGETDIST_STRIDE 次迭代更新,
p ∝ e^{−βF/γ} 梯形权重归一,TD_WellTempered.cpp:143–159)。改动与补充:

1. **区间外的样本不进 ⟨f⟩_π。** `VesLinearExpansion::update` 只在全部 CV 都在基函数区间内时 `addToSampledAverages`(:451–453);
   一次迭代若零样本,梯度/Hessian 失活、系数不更新(VesBias.cpp:441–451,Optimizer.cpp:1002–1009 发 warning)。Sidecar 照做。
2. **区间外不停机(VES 与 METAD/OPES 的 N1 不同)。** PLUMED VES 在区间外照常运行:偏置值按 clamp 后求,**全部** CV 的力都不施加
   (:433–438)。我们:VES 的表宿主不做 `check_inside` 停机(N1 只对 metad/opes/pbmetad/opes_explore);表格网格 = 基函数区间,
   参数 clamp(N1 的 8-ulp 规则),1D 时与 PLUMED 完全等价(值 = 边界值、力 0)。**2D 声明差异**:只有一个 CV 出界时,PLUMED
   连界内 CV 的力也清零(能量与力不自洽),我们的 clamp 表在界内维仍有力。
3. **第一轮多一个样本。** PLUMED 每步累积(含第 0 步),第 0 步不更新,所以第一次迭代用 STRIDE+1 个样本、之后 STRIDE 个。我们:
   新运行的首个边界样本计入平均但不触发更新;每次迭代的样本数 = update_stride(首轮 +1)。续跑不跳首边界(contract §5,
   与不中断运行逐位一致;PLUMED 的 RESTART 会再跳一次首步——声明差异)。
4. **样本数 = update_stride。** 每段边界一个样本,所以 update_stride 决定梯度噪声;文档与报错提示写明(建议 segment_steps 小、
   update_stride ≥ 几十)。VE-V1 重放:`--trajectory-stride` = segment_steps,OPT STRIDE = pace,两边看到同一串样本。
5. **规格补漏**:`pace`、`targetdist_stride`(§2 已改)。`OPTIMIZATION_THRESHOLD`(默认 0)、`FULL_HESSIAN`、`MASK`、
   `EXP_DECAYING_AVER`、`BIAS_CUTOFF` 不做(§6)。
6. **WT 目标的初值**:动态目标在第一次 TARGETDIST_STRIDE 前用系数全 0 时的 F(= 均匀);实现照源码初始化路径,VE-V1 覆盖。

**V1–V6 拟定**:按 §5 原建议定,外加本节 1–5。范围仍是 1D 先行(VE-V1–V3),2D 乘积其次;VE-V4 长任务跑前报计划。

## 8. 实现记录(2026-11-18,Claude)

1. **落点**:新 `sidecar/methods/ves.py`(`Basis`、`VESMethod`);热文件小改:`spec/bias.py`(kind `ves`、`_init_ves`;基函数区间同时存成
   grid_min / grid_max 供表宿主读,序列化往返时只接受与区间相同的值)、`sidecar/methods/__init__.py`、`runtime/openmm_torchforce.py`
   (`PathBMetaD` 方法映射 `ves`、表名 `ves_<bias>`、`stop_outside = False`、周期 CV ↔ fourier / 非周期 ↔ legendre 检查、runner 方法元组)、
   `runtime/molink_force.py` 与 `runtime/api.py`(MOLINK 明确拒绝)、`diagnostics/plumed_driver.py`(`ves_replay`)、`tests/ves/`。
2. **【实测发现】周期 CV 要先走 applyPeriodicity。** PLUMED 的每个参数值都经过 `Value::applyPeriodicity`(+100 偏移的 pbc),
   会把 s 挪最多 9e-14;不做时 Fourier 的梯度差 8.9e-14,超出舍入界。做了以后 Fourier/uniform 也逐位相同。
3. **VE-V1**(181,`plumed4dev`):Legendre/uniform、Legendre/WT、Fourier/uniform、2D Legendre/WT 逐位相同;Fourier/WT ≤ 1.5e-13
   (界 ≥ 9.5e-13)。负对照 5 个(梯度反号、MD 用 aux、Hessian 丢 β、区间外样本不丢、首样本不计)都 > 100× 界。
   原稿 §4 的"常数项用网格和"负对照没有区分力(Σ w p f₀ 在舍入内就是 1),换成了后两个。
4. **VE-V2 / V3**(Reference):节点 ≤ 6e-14;离两端 ≥ 0.3 nm 的内部误差加密 2× 降 17.8 倍(O(h⁴));区间外能量 = 边界值、力 0;
   strict == 本地 lag-1 逐位(本地参考要在 `_fresh` 里补首样本:SegmentRunner 第 0 步不调 `_boundary`);崩溃续跑逐位;区间外不停机、样本被丢。
5. **ala2 CUDA 冒烟**经 api.Job(含续跑)通过;MOLINK 拒绝。**未做**:VE-V4(长任务,跑前报计划);多 walker。
6. **MOLINK 腿(2026-11-18;用户:"没 大gpu 可以给你 用 你就简单对拍 一下就行了 … 主要是整体先施工好")。** 取代 5 里的"MOLINK 拒绝":
   `PathBMolink` 与 PathBMetaD 共用 `_init_table_spec`(含 `stop_outside = False` 与基函数周期检查)。181 证据:DoubleWell2D,区间
   [−0.6, 0.6],运行越过区间不停机,MD 崩溃续跑逐位,终表 vs TorchForce 腿 E 9.3e-7 / F 3.3e-5(界 2.8e-6 / 1.0e-4);ala2 Fourier φ
   经 api.Job(molink)冒烟含续跑通过。证据 `experiments/2026-11-18_molink_new_tables/RESULTS.md`。5090 计时、VE-V4 未做。
