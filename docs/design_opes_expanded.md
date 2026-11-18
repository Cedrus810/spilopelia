# OPES_EXPANDED:设计方案(2026-11-18;EX1–EX6 由 Claude 拟定(用户授权),§7 审阅修订)

**状态(2026-11-18):用户("要我照 VES 的做法……审一遍、拟定决策,然后开工吗?"→"是的")授权 Claude 审阅并拟定;EX1–EX6 = §5 原建议 + §7。** 依据 `docs/method_roadmap.md`(第四项,原标"长期")。用户 2026-11-18:
"这几个我们也要施工"。本稿把架构边界写清:**伞状 ECV(ECV_UMBRELLAS_LINE)是纯 CV 的,路径 B 直接能做;
温度/压力类 ECV(ECV_MULTITHERMAL/MULTIBARIC)需要能量输入及其对位置的导数,超出 §5.5 段边界读 CV 的模型,
建议另立通道,不进第一版。**

**依据(已读):** PLUMED 2.10.1 `src/opes/OPESexpanded.cpp`(925 行)与 ECV 系(`ECVumbrellasLine.cpp`、
`ECVmultiThermal.cpp`、`ECVmultiThermalBaric.cpp`、`ExpansionCVs.{h,cpp}`)+ 官方 doc-v2.10 页(2026-11-18 核对);
时序/表规则沿用 contract §5。

## 1. PLUMED 算的是什么

**偏置(OPESexpanded.cpp:520–584)。** V_n(x) = −(1/β)·log[(1/N_λ)·Σ_λ exp(−Δu_λ(x) + β·ΔF_n(λ))]:
- 实现:`diff_[i] = −Δu_i + ΔF_i/kbt`(:531),diffMax 移位防溢出(:526–539),`bias = −kbt·(diffMax + log(sum/N))`(:579);
- 力:`F_j = −(Σ_λ w_λ·∂Δu_λ/∂a_j)/(Σ_λ w_λ)`,w_λ = e^{diff_λ},∂Δu_λ/∂a_j 是 ECV 的常数导数(:549–551、:582;
  ECV 分量是参数的恒等拷贝,导数链回 CV/能量,ExpansionCVs.cpp:66–85);
- ΔF 在能量单位(:531 的 /kbt;官方注明 DELTAFS 数值要乘 β 才无量纲);
- 无 kernel、无 KDE——整个方法就是一个 λ 上的 log-sum-exp,λ 状态只有 ΔF 向量。

**ΔF 估计器(OPESexpanded.cpp:771–834 初始化、:891–914 每 PACE 更新)。**
- **观测期**:前 OBSERVATION_STEPS(默认 100)个 PACE **不加偏置**,只收集 CV/能量样本(:594–607;首个 MD 步跳过,:587–592);
  初始化:ΔF_i 先取首样本的 Δu_i·kbt(:798–801),再在线平均 ΔF_i = −kbt·log[(1/n)·Σ_t e^{−Δu_i(x_t)}](:802–816);
- **每 PACE 更新**(:891–914):counter++;
  `arg = (bias − rct)/kbt − log(counter−1)`;`increment = kbt·log(1+e^arg)`;
  `diff_i = −Δu_i + (bias − rct + ΔF_i)/kbt − log(counter−1)`;
  `ΔF_i += increment − kbt·log(1+e^{diff_i})`;`rct += increment + kbt·log1p(−1/counter)`(c(t) 估计,重启需要);
- bias 用的是当前 V(x)(更新前的),与 MetaD 的 D1 同序;
- 重启状态 = ΔF 向量 + counter_ + rct_ + time(STATE 文件 :852–889;DELTAFS 等价但 counter 只能恢复到 PRINT_STRIDE 倍数)。

**ECV_UMBRELLAS_LINE(ECVumbrellasLine.cpp)——纯 CV。**
- Δu_{s_i}(s) = Σ_j (s_j − s_i,j)²/(2σ²)(:213–215;等价 ½βκ(s−c_i)²,κ = kbt/σ²;导数 (s−c_i)/σ²,常数);
- 伞数 = 1 + round(‖CV_MAX−CV_MIN‖₂/(σ·SPACING))(:137–142),沿直线均匀布点(:149);周期 CV 满周期时去重尾伞(:165–170);
- ADD_P0:加一个 Δu=0 的"无偏"态(:114–120、:197);
- **BARRIER 不改伞、不改 κ**,只把首个观测点处的 ΔF 初值 clamp 到 barrier/kbt(:261–269,默认 ∞);
- LOWER_HALF_ONLY:伞只在 s < c_i 一侧起作用(:195–208)——v1 不做;
- 一个 SIGMA 管所有 CV 和伞(:128);CV 量纲要用户自己配平(官方注明)。

**ECV_MULTITHERMAL(ECVmultiThermal.cpp)——需要能量。** Δu_{β′} = (β′−β)·U(:145、:163–164、:188;derECVs = β′−β₀
为常数);U 是体系内能,∂V/∂x = [Σ_λ w_λ(β_λ−β₀)/Σ_λ w_λ]·∂U/∂x。**能量及其梯度不在我们的 CV 通道里**
(CVSet 只算位置的几何函数;物理力 OpenMM 内部有、路径 B 拿不到标量 × 物理力的乘法点),详见 §3.6。
ECV_MULTITHERMAL_MULTIBARIC 再加 (β′p′−βp)·V 项,同样被挡。

## 2. 我们怎么做(建议)

| 部分 | 做法 | 理由 |
|---|---|---|
| 范围 | v1 只做 **ECV_UMBRELLAS_LINE**(纯 CV),1D 先行、2D 随后(≤3 维联合网格,规则同 MetaD) | 只有它不碰能量通道 |
| Sidecar 方法 | `method "opes_expanded"`,**新文件** `sidecar/methods/opes_expanded.py`:伞心/σ 布点、ΔF 向量 + counter + rct、观测期逻辑、每 PACE 的 ΔF 更新(逐行移植 :771–834、:891–914) | 状态小(向量 + 两个标量),估计器与 kernel 无关 |
| MD 端 | 路径 B **表**:sidecar 在用户网格上算 V(s) = −kbt·log[(1/N)Σ_λ e^{−Δu_λ(s)+ΔF_λ/kbt}],每 PACE 重提交(D1,lag-1);表名 `opesexp_<bias>`。不用 Lepton 组合式:λ 数可到几十个,表达式随 λ 增长,而表是每次整算(O(nodes×λ) 一次,和 opes 的表成本同级) | 与 opes 同构,无新 runtime |
| 观测期 | 前 OBSERVATION_STEPS 个 update 边界:sidecar `prepare` 返回**全零表**(无偏置),MD 正常跑;sidecar 累积观测样本;初始化后开始提交真表。首个样本(initial)不算观测 | PLUMED 观测期同样无偏置;零表避免协议新分支(RESULT.parameters 必须有值) |
| 时序 | PACE = segment_steps × update_stride;每 PACE 一次 ΔF 更新,bias 用提交前的 V(D1);观测期长度 = OBSERVATION_STEPS × PACE,必须落在 update 边界网格上(启动时校验) | 照 §5 模式 |
| 状态 | ΔF 向量、counter、rct、观测累积器进 checkpoint;DELTAFS/STATE 文件续跑不做(照旧 checkpoint 逐位续跑) | 与 MetaD/opes 同 |
| 规格 | kind `opes_expanded`:必填 sigma、cv_min、cv_max、pace、temperature;可选 spacing(默认 1)、add_p0、observation_steps(默认 100)、barrier(默认 ∞=不 clamp)、grid_min/grid_max/grid_bin(表网格);**不做** walkers_mpi、lower_half_only、multithermal/multibaric/ecv_custom/ecv_linear/ecv_umbrellas_file | v1 最小面 |

**动的文件清单(施工时)**:新 `sidecar/methods/opes_expanded.py`;热文件小改:`spec/bias.py`、
`sidecar/methods/__init__.py`、`runtime/openmm_torchforce.py`、`runtime/api.py`、`diagnostics/plumed_driver.py`
(新 `opes_expanded_replay`)、新 `tests/opes_expanded/`。

## 3. 做不到或会不一样的地方

1. **⟨·⟩ 与 ΔF 的子采样口径**:PLUMED 每 PACE 用当前构型更新 ΔF——我们的 PACE 就是 update 边界,这一点天然对齐,
   **没有** PBMetaD/VES 那种子采样估计量问题(ΔF 更新本来就只发生在 PACE)。
2. **bias 的表插值**:V 在伞心附近光滑,无截断跳变;表样条 vs 解析的差随网格加密消失(VE-V2 同款量化)。
3. **BARRIER 只影响初值**(:261–269),v1 照做;它不是运行时 clamp——文档写明,避免误读。
4. **MULTITHERMAL/MULTIBARIC 被架构挡住(勘误:不是"成本"问题,是通道缺失)**:∂V/∂x = w̄·∂U/∂x,其中 w̄ =
   Σ_λ w_λ(β_λ−β₀)/Σ_λ w_λ 是**每步变化**的标量乘在**物理力**上;路径 B 的力全部来自 CV 表/TorchForce autograd,
   拿不到 ∂U/∂R。可行路线只有:(a) ②-b PythonTorchForce 的每步统计 + 自定义力;(b) OpenMM 侧"力缩放"包装 Force
   (把 w̄ 乘进整个 System 的力,加一个 CustomCVForce 读能量——OpenMM 没有现成原语)。两条都要立独立设计,
   **不进本版**;v1 的伞态版不受影响。
5. **能量单位口径**:ΔF 以 kbt 存储与否要和 PLUMED 对齐(PLUMED 存能量单位、用时 /kbt,:531;我们照抄,重放对拍自然覆盖)。
6. 3 维联合网格上限、混合周期拒绝(N3):表是联合的,规则同 MetaD。

## 4. 验证计划

| 编号 | 内容 |
|---|---|
| EX-V1 | Sidecar vs `plumed driver --noatoms` OPES_EXPANDED + ECV_UMBRELLAS_LINE 重放:ΔF_i 逐态、rct、bias 逐帧;观测期(无偏置 + 初始化)、ADD_P0、伞去重(满周期)、BARRIER clamp 初值;负对照:ΔF 不更新、increment 丢 −log(counter−1) 项、diffMax 移位丢掉 |
| EX-V2 | 表 vs 解析 log-sum-exp(内部/边缘格子),样条力 vs 解析力 |
| EX-V3 | runner:strict == 本地 lag-1 参考逐位(观测期 + 正常期);崩溃续跑逐位(含观测中断续跑);出网格干净停止 |
| EX-V4 | (长任务,跑前报计划)解析模型:多温度/多伞的展开系综采样 vs 精确加权混合;ΔF 收敛轨迹 |
| 回归 | spec/api 全量 + 既有方法不受影响用例 |

## 5. 决定(2026-11-18;Claude 拟定,用户授权)

| # | 问题 | 建议 |
|---|---|---|
| EX1 | v1 范围 | 只 ECV_UMBRELLAS_LINE;1D 先行、2D 随后;MULTITHERMAL/MULTIBARIC 等能量通道立独立设计后再说(§3.4) |
| EX2 | kind/方法名 | kind `opes_expanded`、method `opes_expanded`、表名 `opesexp_<bias>` |
| EX3 | MD 表示 | 路径 B 表(每 PACE 全量重算重提交);不用 Lepton 多 λ 表达式 |
| EX4 | 观测期 | 全零表方案;OBSERVATION_STEPS 默认 100,观测期长度必须在 update 边界网格上(启动校验);观测期 ΔF 初始化逐行移植(:798–816) |
| EX5 | 选项面 | spacing、add_p0、observation_steps、barrier(初值 clamp);不做 lower_half_only / 自定义伞文件 / walkers |
| EX6 | 验证顺序 | EX-V1–V3 先行;EX-V4 长任务,跑前报计划 |

## 6. 不做

- ECV_MULTITHERMAL / ECV_MULTITHERMAL_MULTIBARIC / ECV_LINEAR / ECV_CUSTOM / ECV_UMBRELLAS_FILE(能量通道或自定义
  ECV 输入,另立设计);LOWER_HALF_ONLY;WALKERS_MPI;DELTAFS/STATE 文件续跑;每步更新(②-b)。

## 7. 审阅修订(2026-11-18,Claude;依据 PLUMED 2.10.1 `src/opes/OPESexpanded.cpp`、`ECVumbrellasLine.cpp`)

原稿备份 `experiments/2026-11-18_opes_expanded/design_opes_expanded.before_claude_review_20261118.md`。核对成立、不改的:
偏置 = −kT(diffMax + log(Σe^{diff−diffMax}/N)),diff_i = −Δu_i + ΔF_i/kT(:520–584);每 PACE 的 ΔF / rct 更新(:891–914);
观测期无偏置(deltaF_size_ = 0 时 calculate 直接返回,:521–523);伞心布点与满周期去尾(ECVumbrellasLine.cpp)。补明:

1. **ARG 的含义。** PLUMED 的 OPES_EXPANDED 吃 ECV 动作的输出分量(`ARG=ecv.*`,分量是 CV 的恒等拷贝);我们的 kind
   `opes_expanded` 直接写 CV 和伞参数,相当于内嵌一个 ECV_UMBRELLAS_LINE。重放时两边按这个对应关系写输入。
2. **首步与观测。** 第一步跳过(isFirstStep_,:587–592),**唯一例外**:OBSERVATION_STEPS = 1 时第一步就是那次观测(:589)。
   观测样本取在 step % PACE == 0 的 update 边界;第 OBSERVATION_STEPS 次观测时 `init_fromObs` 后直接 return,**这一步不做
   updateDeltaF**;之后 counter = 1(单 walker),下一个 PACE 起正常更新。
3. **初始化公式**(:798–816):第一个观测点的 ECV 先按 BARRIER/kT 夹(只有这一点),ΔF_i = kT·Δu_i(x₀);t = 1…n−1 依次
   ΔF_i −= kT·[log1p(e^{d}) + log1p(−1/(1+t))](d > 0 时用 d + log1p(e^{−d}) 防溢出),d = −Δu_i(x_t) + ΔF_i/kT − log t。
   逐行移植(含分支)。
4. **伞数取整**:size = 1 + round(L/(σ·SPACING)),C++ `std::round`(半数远离零);Python 实现用 floor(x + 0.5)。
5. **周期 CV**:PLUMED 的参数先过 applyPeriodicity,差用 `difference`(带 pbc);照 MetaD 的移植做。
6. **表网格外**:沿用 N1(读数出网格停机),和 METAD/OPES 相同;用户网格应比 CV_MIN/CV_MAX 宽(伞势在外面二次增长)。

**EX1–EX6 拟定**:按 §5 原建议,外加本节 1–6。验证:EX-V1–V3 先行,EX-V4 长任务跑前报计划。

## 8. 实现记录(2026-11-18,Claude)

1. **落点**:新 `sidecar/methods/opes_expanded.py`(`OPESExpandedMethod`);热文件小改:`spec/bias.py`(kind `opes_expanded`)、
   `sidecar/methods/__init__.py`、`runtime/openmm_torchforce.py`(PathBMetaD 方法映射、表名 `opesexp_<bias>`、runner 方法元组)、
   `runtime/molink_force.py` 与 `runtime/api.py`(MOLINK 明确拒绝)、`diagnostics/plumed_driver.py`(`opes_expanded_replay`)、
   `tests/opes_expanded/`。
2. **EX-V1**(181,`plumed4dev`,ECV_UMBRELLAS_LINE + OPES_EXPANDED,PRINT_STRIDE 1):一维 11 伞、周期满周期 18 伞 + P0 + BARRIER、
   二维 6 伞 + P0、OBSERVATION_STEPS = 1,ΔF / rct / V / dV/ds 逐位或 ≤ 4e-15(界 ≥ 2.5e-11);负对照 4 个(不更新 ΔF、丢 −log(counter−1)、
   不夹 BARRIER、不跳首步)都 > 100× 界。原稿 §4 的"diffMax 移位丢掉"不能作负对照(移位解析抵消,不溢出时只差舍入),换成后两个。
3. **EX-V2 / V3**(Reference):观测期表全零;初始化后节点 ≤ 3e-13、内部(离端 ≥ 0.3 nm)样条误差加密 2× 降 14.7 倍;strict == 本地
   lag-1 逐位(本地参考要照 `_set_target` 只在表变化时提交——观测期的零表不升版本);lag-0 在初始化后一段分叉;观测期内与初始化后的
   崩溃续跑都逐位;出网格停机。测试网格要比伞线宽:伞会把粒子推过势垒(网格 [−0.9, 0.9] 时读数到了 0.99)。
4. **ala2 CUDA 冒烟**经 api.Job(含续跑)通过:10 次观测、第 5000 步初始化、22 个态;MOLINK 拒绝。**未做**:EX-V4(长任务,跑前报计划)。
5. **MOLINK 腿(2026-11-18;用户:"没 大gpu 可以给你 用 你就简单对拍 一下就行了 … 主要是整体先施工好")。** 取代 4 里的"MOLINK 拒绝":
   `PathBMolink` 与 PathBMetaD 共用 `_init_table_spec`;EX3 的"路径 B 表"两条腿都成立。181 证据:DoubleWell2D 2D(x, y)、15 伞 + P0、
   观测 4 个 PACE,MD 崩溃(初始化之后)续跑逐位,终表 vs TorchForce 腿 E 6.2e-6 / F 5.0e-5(界 1.9e-5 / 1.5e-4);ala2 φ 18 伞 + P0
   经 api.Job(molink)冒烟含续跑通过。证据 `experiments/2026-11-18_molink_new_tables/RESULTS.md`。5090 计时、EX-V4 未做。
