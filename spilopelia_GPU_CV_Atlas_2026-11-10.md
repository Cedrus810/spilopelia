# Spilopelia GPU-Native CV Algorithm Atlas

> **版本** v0.2 · 2026-11-13 整理（文件名保留原创建日期）· 技术路线 / 算法候选；现状见 §0，近期顺序见 §7。
> **目标** 设计覆盖 ~194 类 CV、descriptor、复合算子的大规模 GPU-native enhanced-sampling 算法库。  
> **原则** 不把 PLUMED Action 名称当 CUDA kernel 边界；先设计可复用的数学 primitive，再编译成 device-resident value / VJP / bias / force pipeline。

## 0. 核查基础：哪些东西已经做了

2026-11-13 按本地工作区源码、原始计时 JSON 和验收日志核对；最新实现与实验到 2026-11-11。设计基准仍为 `OpenMM_ES_Plan_v0.3.md`，数学与时序以 `docs/physics_contract.md` 为准。实现状态入口是 [STATUS](docs/STATUS.md)，接手入口是 [最新交接](docs/HANDOVER_2026-11-27.md)（2026-12-07 更新；11-13 版在 `docs/archive/handover/`）。

| 路线 | 当前状态 | 证据 |
|---|---|---|
| M1 / M2 / pair / secondary DRMSD | 原生几何、静态 bias、1–3D 表、eABF spring、coordination / contacts、alpha / antibeta DRMSD 已实现 | `experiments/2026-11-05_molink_m2/RESULTS.md`、`experiments/2026-11-07_molink_coordination/RESULTS.md` |
| RMSD / gyrate | OPTIMAL / SIMPLE、不同 align / displace 权重、gyrate 已实现；RMSD 有 5090 计时，gyrate 单独计时待补 | `experiments/2026-11-08_molink_rmsd/RESULTS.md` |
| A1 hydration | 原生精确乘积及 VJP 已实现；0.6.1 优化有同卡对照 | `experiments/2026-11-10_molink_hydration/RESULTS.md`、`experiments/2026-11-10_molink_perf/RESULTS.md` |
| A2 groups / COMBINE | COM / CENTER、组点几何与非嵌套 COMBINE 已实现 | `experiments/2026-11-10_molink_a2_groups/RESULTS.md` |
| A3 PATHMSD | s / z 共享帧 MSD，值／力、路径 B、恢复和 5090 计时已完成 | `experiments/2026-11-11_molink_pathmsd/RESULTS.md` |
| A5 neighbour integration | MOLINK 已提供 OpenMM 邻居对接口；hydration 已接入，已测配置下与全部对逐位一致；默认关 | `experiments/2026-11-11_molink_neighbor_hydration/RESULTS.md` |
| A4 / A6 | （2026-12-07 更正）已完成：A4 secondary OPTIMAL / SIMPLE 于 0.8.1（11-13），A6 Q4/Q6 与 local_q4 / local_q6 于 0.8.2–0.8.5（11-13～11-14） | `docs/STATUS.md`、`experiments/2026-11-13_molink_ss_rmsd/RESULTS.md`、`experiments/2026-11-14_local_q/RESULTS.md` |
| P2 / P3 | 后续族尚未实现 | §7 |

（2026-12-07：模块现为 0.8.22，当前状态以 `docs/STATUS.md` 为准；下面这条是 11-13 时的记录。）
- **当前模块**：`ost_geom_bias` 源码 0.8.0；采用新底座 `np-20261110T155946` 的 `tests/molink` 为 105 passed；默认旧底座为 97 passed、8 skipped（邻居表接口缺失）。这些是指定构建的已有测试结果，本次未重跑。
- **性能分层**：WT-MetaD φ/ψ 与十万对 coordination 的循环吞吐分别为 1098、1041 ns/day（RTX 5090、DHFR，含本实现的 Sidecar / 换表 / 后台 checkpoint）；RMSD、PATHMSD、hydration 表中的增量是 CV／bias 额外开销。两种量分别使用。
- **已有求和约束**：原子力按固定顺序 gather；邻居位图的整数 `atomicOr` 与顺序无关。已测确定性和恢复保持；不同 Context 的整条轨迹对照需匹配 `DeterministicForces`。ABI 坐标／力缓冲区是 float32，内部 double 计算不恢复输入精度。
- **执行边界**：当前原生模块直接在 runtime stream 上发 kernel；尚无通用 CV graph 编译器，也未验证原生模块的 CUDA Graph replay。TorchForce 已开启 Graph 的结果与这些原生优化分开归因。
- **邻域边界**：hydration 是首个消费者；现有接口不等于通用 CSR、所有 CV 共享扫描或 Q4/Q6 已完成。小组 L=25 时邻居表略慢，大组 L=256 时获益；API 配置接入和适用范围整理见 §7 的 E1。

**术语**：`PL` 表示 PLUMED 2.10 文档里有同名/近名功能，`NEW` 是这里提出的自定义 CV；`OFF` 是主要作为离线诊断，不保证适合在线施加 bias。名称相似≠数值语义完全相同。`B`=平滑并可解析求导，`P`=分段可微/需处理不连续或简并，`D`=默认仅诊断。

## 1. 真正只需要 12 类 GPU 原语

| Primitive | CUDA 算法方案 | 供谁复用 | 主要性能/数值风险 |
|---|---|---|---|
| G0: Coordinate/PBC | float3 gather / SoA staging；reduced triclinic MIC；group unwrap | 所有几何 CV | 不正确 MIC、组链断裂、非零净电荷的 PBC 歧义 |
| G1: Geometry+VJP | 距离平方、角度、二面角、平面、叉积；解析梯度 | 几何/蛋白/离子/核酸 | 几何退化、共线、跨越 ±π |
| G2: Neighbor/Spatial | cell-linked lists、Morton keys、radix sort、count-scan-scatter、Verlet + skin | hydration、pair/contact、晶体、graph | overflow、邻居漏项、checkpoint 状态 |
| G3: Segmented Reduce | warp/block shuffle、two-level reduction、固定树、deterministic CSR gather | coordination、descriptor、force | atomics、不均匀 degree、FP32 累加 |
| G4: Quaternion/3×3 | fused covariance + QCP/Jacobi，4×4 eigensolver；VJP | RMSD、PATH、secondary、rigid orient | 近零 RMSD、简并、alignment/displacement 权重不同 |
| G5: Sort/Select | stable segmented radix sort、bitonic for short lists、top-k、tie keys | PIV、nearest、quantiles、permutation | tie、排序穿越、稀疏结果维度 |
| G6: Sparse Graph | CSR SpMV、degree、triangle motifs、迭代 eigensolver | SPRINT、cluster、percolation | 特征值间隔、谱梯度、图拓扑突变 |
| G7: Angular Harmonics | 实球谐 `Y_lm` 递推、SOAP power spectrum、spherical moments | Q4/Q6、local order、SOAP/ACE | r→0、极角坐标奇点、旋转协变/不变语义 |
| G8: Grids/Fields | texture/三次 spline、occupancy voxel、SDF、FFT/NUFFT | cavity、pore、density、EM、SAXS | cell 更新、边界梯度、grid approximation |
| G9: Smooth Assignment | logsumexp、Sinkhorn、softmin、soft matching | ion occupancy、symmetry、soft permutations | temperature、收敛、熵正则改变 CV |
| G10: Path/Statistics | batched reference metric、stable softmax、Mahalanobis、fixed matrix | PATH、PCA/TICA、PCAVARS | frame weights、历史状态、路径重参数化 |
| G11: Neural VJP | fused tiny MLP、fixed-shape GNN、descriptor Jacobian contraction | DeepTICA、VAMP、reaction progress | 网络数值/训练域、可微 ops、Tensor Core 收益 |

**共同执行结构**：OpenMM device position → 同步 PBC/gather → 共享中间特征（pair list、方向向量、邻域）→ 各 CV 的值和 *稀疏局部导数* → 设备上的 bias 值与上游导数 `dB/ds` → VJP `J^T (dB/ds)` → 确定性的 per-atom force gather。不要显式构造 `N_atoms × N_CV` 全梯度矩阵。

## 2. 先列功能宇宙：194 个 CV/descriptor 候选

> 下面每一个条目都标出适用 GPU 原语；只有 `B` 类可以直接列入 biased-MD 候选。`P` 需要正则/约束后才开放 biased 模式。某些 `PL` 属实验模块或社区子模块，不能宣称 PLUMED 默认安装可用。

### A. 基础几何、分子形状、刚体运动（18 种）

| CV | 来源/导数 | 最合适的 GPU 算法（G 编号） |
|---|---|---|
| 01. 多组质心 `COM / CENTER` | PL/B | weighted block reduction + MIC unwrap（G0,G3） |
| 02. group-group distance | PL/B | 两个中心 reduction + fused distance/force distribute（G1,G3） |
| 03. point-line / point-axis projection | PL/B | vector dot/cross，处理零长度轴（G1） |
| 04. `DISTANCES` / pair-distance vector | PL/B | batched pair distance kernel，保留 pair-to-atom map（G1） |
| 05. nearest-group distance / softmin | PL/P; NEW/B | warp min 或 logsumexp 距离；hard min 的 argmin 切换非光滑（G2,G5,G9） |
| 06. `ANGLE` / angle-vector | PL/B | atan2(cross norm,dot) + analytic VJP（G1） |
| 07. `TORSIONS` / correlated torsions | PL/B | 4-point gradient，batch per torsion，periodic embedding（G1） |
| 08. `PLANE` / signed plane distance | PL/B | plane normal + analytic VJP（G1） |
| 09. `GYRATION` / Rg² | PL/B | fused weighted center + second moment（G3） |
| 10. gyration tensor | PL/B | 3×3 symmetric moments + eigenvalues（G3,G4） |
| 11. asphericity / acylindricity | NEW/P | eigenvalue invariants；eigenvalue crossing 需处理（G4） |
| 12. inertia tensor / principal axis | NEW/P | 3×3 eigensolver + spectral VJP（G4） |
| 13. group dipole / `DIPOLE` | PL/B | charge-weighted sum + origin/PBC contract（G0,G3） |
| 14. group relative orientation quaternion | NEW/P | covariance fit + quaternion product；sign ±q 等价（G4） |
| 15. chirality / signed tetrahedral volume | NEW/B | triple product + 4-atom analytic VJP（G1） |
| 16. `PUCKERING` | PL/B | Cremer–Pople ring modes / ring-plane projection（G1,G3） |
| 17. local curvature / bend / twist | NEW/B | windowed centerlines + vector calculus（G1,G3） |
| 18. multigroup relative rigid pose | NEW/P | Kabsch per domain + SO(3) geodesic/quaternion sign handling（G4） |

### B. RMSD、参考结构、路径、降维（18 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 19. `RMSD SIMPLE` | PL/B | weighted center + squared residual（G3） |
| 20. `RMSD OPTIMAL`, same weights | PL/P | QCP max eigen / quaternion + envelope VJP（G4） |
| 21. RMSD with distinct alignment/displacement weights | PL/P | general 4×4 eigenpairs + eigenvector sensitivity（G4） |
| 22. `DRMSD` | PL/B | fixed selected pair distances / two-level reduction（G1,G3） |
| 23. `MULTI_RMSD` | PL/P | domains batched alignment + combine（G4） |
| 24. `PCARMSD` | PL/P | aligned displacement + projection onto PCA modes（G4,G10） |
| 25. `PATHMSD` progress s | PL/P | batched RMSD/MSD + stable weighted mean（G4,G10） |
| 26. `PATHMSD` distance z | PL/P | batched RMSD/MSD + logsumexp（G4,G10） |
| 27. general `PATH` in CV space | PL/B | precomputed frames, diagonal/metric distance, fused softmax（G10） |
| 28. `GEOMETRIC_PATH` / `GPATH` | PL/P | local segment projection + robust candidate handling（G10） |
| 29. `ADAPTIVE_PATH` | PL/P | mutable reference images, versioned updates, checkpoint state（G10） |
| 30. `PROPERTYMAP` | PL/P | nearest/template soft-weighted properties（G10） |
| 31. `PCAVARS` | PL/B | fused projection of aligned Cartesian coordinates（G4,G10） |
| 32. Mahalanobis metric | PL/B | Cholesky / precomputed inverse-covariance matvec（G10） |
| 33. periodic-torsion PCA coordinates | NEW/B | sin/cos(φ) embedding + sparse projection（G1,G10） |
| 34. TICA/VAMP linear kinetic coordinates | NEW/B | trained linear projection of descriptors（G10） |
| 35. Wasserstein distance of feature distributions | NEW/B* | entropic Sinkhorn with converged/controlled gradient（G5,G9） |
| 36. Gaussian-kernel MMD distance | NEW/B | kernel sum reduction between feature lists（G3,G9） |

**特殊说明**：PLUMED `PATHMSD` 的每帧 MSD、权重、PBC 和 s/z 公式以本项目 `docs/rmsd_path.md` 的现行物理 contract 为准。自定义 Wasserstein/MMD 不可假装和 PLUMED 原 CV 等价；若 Sinkhorn 迭代未收敛，梯度是截断算法的梯度而不是理想最优输运的梯度。

### C. 邻域、接触、氢键、溶剂、离子（22 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 37. `COORDINATION` global sum | PL/B; native 已有 | cutoff neighbor traversal + pair block reduction（G2,G3） |
| 38. `COORDINATIONNUMBER` per center | PL/B | CSR neighbor rows + segmented sum（G2,G3） |
| 39. `CONTACTMAP` reference distance | PL/B | pair switch + weighted residual（G1,G3） |
| 40. `CONTACT_MATRIX` | PL/B | sparse weighted adjacency, no dense N² unless small（G2,G6） |
| 41. `DISTANCE_MATRIX` | PL/B | pair feature kernel + CSR（G2,G6） |
| 42. smooth minimum distance | NEW/B | stable logsumexp, contributions back to pairs（G2,G9） |
| 43. `NEIGHBORS` / kNN vector | PL/P | radix selection or warp-local bitonic + deterministic ties（G2,G5） |
| 44. `HBOND_MATRIX` | PL/B | D-H···A distance + angle switches（G1,G2） |
| 45. `HBPAMM_MATRIX` | PL/B | local donor/acceptor geometric descriptors + mixture evaluation（G1,G2） |
| 46. salt-bridge occupancy | NEW/B | residue sidechain charges centers + 2-body switches（G1,G2） |
| 47. water bridge occupancy | NEW/B | water per-row donor+acceptor switched product, fused VJP（G1,G2） |
| 48. metal first-shell coordination | NEW/B | metal–donor candidate list + element-aware switch（G2,G3） |
| 49. permutation-invariant Na+ site occupancy | NEW/B | smooth sum/capped per-ion occupancy, no argmin switch（G2,G9） |
| 50. multi-ion occupancy distribution | NEW/B | soft assignment / elementary symmetric polynomials（G3,G9） |
| 51. ligand pocket hydration count | NEW/B; Torch / native 已有 | per-water product / VJP；可选 MOLINK 邻居位图（G2,G3） |
| 52. water residence proxy (instantaneous) | NEW/B | smooth pocket membership; *residence time* requires history（G2） |
| 53. shell density / shell count | NEW/B | differentiable radial window + pair reduction（G2,G3） |
| 54. RDF / binned RDF descriptors | NEW/B | Gaussian or compact B-spline radial soft bins（G2,G3） |
| 55. `COORDINATION_MOMENTS` | PL/B | radial weighted moments in one pair traversal（G2,G3） |
| 56. `PAIRENTROPY` / radial entropy proxy | PL/B | soft histogram + log-safe per-bin reduction（G3,G8） |
| 57. local ion screening cloud | NEW/B | element/charge weighted radial density, no PME required for local descriptor（G2,G3） |
| 58. cross-interface water density | NEW/B | geometry-defined signed regions + smooth radial kernel（G1,G2） |

**邻居表边界**：现有 rational `coordination` 如果没有有限 cutoff，不能在不改变数学定义的前提下丢弃远距离 pair。`hydration` 的 quintic compact support 则允许严格无损裁剪。不要把两者混为一谈。

### D. 蛋白折叠、域运动、GPCR/SERT 特征（19 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 59. `ALPHARMSD` DRMSD | PL/B; native 已有 | one segment/block + sparse force gather（G1,G3） |
| 60. `ANTIBETARMSD` DRMSD | PL/B; native 已有 | strand pair cutoff + segment kernel（G1,G3） |
| 61. `PARABETARMSD` DRMSD | PL/B | parallel strand candidate generation + same segment engine（G1,G3） |
| 62. alpha/beta `OPTIMAL` or `SIMPLE` | PL/P | batched 30-atom quaternion/residual solver（G4） |
| 63. smooth DSSP-like hydrogen bond score | NEW/B | backbone geometry and energy surrogates; not literal DSSP（G1,G2） |
| 64. sidechain χ₁/χ₂ rotamer CV | NEW/B | periodic sin/cos feature + von Mises soft populations（G1） |
| 65. sidechain rotamer-coupling matrix | NEW/B | batched dihedral product/correlation（G1,G3） |
| 66. domain closure angle | NEW/B | group-centre and principal-axis geometry（G1,G4） |
| 67. helix-axis tilt | NEW/P | batched segment PCA or endpoint tangent（G4） |
| 68. helix bending/twisting | NEW/B | local axial windows and curvature kernels（G1,G3） |
| 69. residue-residue contact fraction | NEW/B | filtered residue pairs, soft contact sum（G2,G3） |
| 70. backbone native Q / fraction of contacts | NEW/B | fixed native pair list + sigmoid switches（G1,G3） |
| 71. loop disorder / local DRMSD | NEW/B | short-range pair reference reduction（G1,G3） |
| 72. ligand pose relative to pocket | NEW/P | reference fit of pocket / ligand centroid + orientation（G4） |
| 73. ligand exit vector / progress | NEW/B | projected COM displacement along channel spline（G1,G10） |
| 74. GPCR TM6-out displacement | NEW/B | centre-of-mass of TM6–TM3 marker groups（G1,G3） |
| 75. GPCR DRY / NPxxY microswitch CV | NEW/B | selected χ/contacts/H-bonds weighted combination（G1,G2） |
| 76. SERT Na1 / Na2 occupancy | NEW/B | type-aware Na–site coordination, exchange-symmetric soft assignment（G2,G9） |
| 77. SERT Tyr95/Tyr176/Asp98 network | NEW/B | χ rotamer + hydrogen bond geometry + Na-site occupancy（G1,G2） |

**价值**：GPCR 激活、配体脱离、Na-coupling 本质上是多模态动力学。把上述组合成 2–3 个保留物理可解释性的 CV，比把所有残基塞进一个大神经网络更容易做误差归因。但这类 CV 的生物物理意义需用对照态/状态分布验证，不能把一个几何指标直接宣布为“激动/拮抗”分类器。

### E. RNA / DNA / 核酸配对（14 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 78. `ERMSD` | PL/B | 各碱基局部 frame + pairwise orientation-aware vector features（G1,G2） |
| 79. nucleobase stacking score | NEW/B | base plane normals + centroid offset/coplanarity（G1,G2） |
| 80. Watson-Crick H-bond network | NEW/B | base-specific D-H···A geometry weighted product（G1,G2） |
| 81. noncanonical base-pair similarity | NEW/B | geometric descriptors vs multiple reference motifs（G1,G10） |
| 82. sugar pucker / pseudorotation | NEW/B | 5-member ring torsions + periodic complex mode（G1） |
| 83. glycosidic χ torsion | NEW/B | torsion analytic VJP（G1） |
| 84. η/θ pseudotorsion | NEW/B | multi-residue anchor torsions（G1） |
| 85. base-pair opening / buckle / propeller | NEW/P | relative base frame and SE(3) orientation（G4） |
| 86. base-pair step twist / roll / tilt | NEW/P | batched local base frames（G4） |
| 87. RNA loop contact signature | NEW/B | reference contact list and DRMSD（G1,G2） |
| 88. G-quadruplex tetrad planarity | NEW/B | plane/ring normal, tetrad distance, H-bond switches（G1,G2） |
| 89. nucleic acid ion-binding site occupancy | NEW/B | permutation-invariant ionic coordination（G2,G9） |
| 90. helicity/stacking continuity | NEW/B | per-step local dot products + chain reduction（G1,G3） |
| 91. nucleic acid ligand intercalation | NEW/B | inter-base separation + ligand plane orientation + smooth occupancy（G1,G2） |

`ERMSD` 与一般 RMSD 根本不是同一物理量：前者用碱基局部坐标系以及碱基间相对位置/方向定义结构距离，不能仅靠普通对齐核替代。

### F. 晶体、成核、局部环境与对称性（21 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 92. `Q1` | PL/B | spherical harmonics l=1 + neighbor row reductions（G2,G7） |
| 93. `Q3` | PL/B | l=3 harmonic recurrence + reduction（G2,G7） |
| 94. `Q4` | PL/B | l=4 complex/real spherical harmonics + norm（G2,G7） |
| 95. `Q6` | PL/B | l=6 harmonics + norm（G2,G7） |
| 96. `LOCAL_Q4` / `LOCAL_Q6` | PL/B | local average of q_lm across neighbor graph（G2,G7） |
| 97. rotationally invariant W4/W6 (bispectrum) | NEW/B | Wigner-3j contraction of q_lm (small fixed tensor)（G7） |
| 98. bond orientation correlation / dot(q6_i,q6_j) | NEW/B | neighbor edge dot, graph reduction（G2,G7） |
| 99. crystalline-connection count / `NLINKS` analogue | PL近似/B | smooth threshold on bond-order correlations（G2,G7） |
| 100. `HEXACTIC_PARAMETER` | PL/B | 2D e^{i6θ} angular order per neighbor row（G2,G7） |
| 101. `TETRAHEDRAL` | PL/B | angular local symmetry function（G2,G7） |
| 102. `TETRA_ANGULAR` | PL/B | pair-of-neighbor angle sum, O(k²) locally（G2,G7） |
| 103. `TETRA_RADIAL` | PL/B | neighbor radial feature and reduction（G2,G7） |
| 104. `FCCUBIC` | PL/B | cubic rotational symmetry directional polynomial（G2,G7） |
| 105. `SIMPLECUBIC` | PL/B | six-direction local cubic symmetry measure（G2,G7） |
| 106. BCC/FCC/HCP local reference similarity | PL/NEW/B | `ENVIRONMENTSIMILARITY` Gaussian template overlap（G2,G7,G9） |
| 107. diamond lattice local similarity | PL/NEW/B | 4-neighbor tetrahedral template match（G2,G9） |
| 108. `SMAC` molecular orientation | PL/B | COM/rigid orientation + angular pair kernel（G2,G4） |
| 109. `ATOMIC_SMAC` | PL/B | orientational environment matching（G2,G7） |
| 110. SOAP power spectrum | NEW/B | radial basis × spherical harmonics × contraction（G2,G7） |
| 111. ACE low-order invariant | NEW/B | finite-body equivariant invariant polynomial tensor contractions（G7） |
| 112. local structure motif assignment | NEW/B | softmax over crystal environment templates（G7,G9） |

注意：Q4/Q6 的邻居权重、归一化、`LOCAL_Qx` 平均方式与不同软件的定义可能不同。晶核大小可以是平滑晶态概率之和，但真正的「最大连通晶核原子数」不连续，不能直接作为常规有力偏置的 CV。

### G. Graph / Spectral / Topology（19 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 113. weighted contact adjacency | PL/B | distance switch → symmetric sparse CSR（G2,G6） |
| 114. H-bond adjacency | PL/B | donor–acceptor edges with angle features（G2,G6） |
| 115. contact graph node degree | NEW/B | CSR weighted row sums（G3,G6） |
| 116. weighted degree distribution moments | NEW/B | segmented moment sum, histogram soft bins（G3,G6） |
| 117. `SPRINT` Perron eigenvector CV | PL/P | sparse power/Lanczos + eigenvector VJP（G6） |
| 118. largest eigenvalue of contact matrix | NEW/P | Lanczos λmax + Hellmann–Feynman gradient（G6） |
| 119. algebraic connectivity λ₂(L) | NEW/P | sparse constrained eigensolver, gap checks（G6） |
| 120. spectral gap λ₁−λ₂ | NEW/P | two eigenvalues + spectral sensitivity（G6） |
| 121. graph triangle count Tr(A³) | NEW/B | sparse triangle intersections / weighted motifs（G6） |
| 122. soft graph cycle score | NEW/B | low-order trace powers (trace A³/A⁴)（G6） |
| 123. weighted clustering coefficient | NEW/B | local triangle moments + stable denominators（G6） |
| 124. `DFSCLUSTERING` connected components | PL/D | parallel union-find / hooking; index discrete（G6） |
| 125. `CLUSTER_NATOMS` largest component | PL/D | component sizes + segment reduction（G6） |
| 126. soft cluster-size surrogate | NEW/B | spectral filter / diffusion kernel, explicit approximation（G6） |
| 127. connectedness / percolation heuristic | NEW/P | randomized-walk return, resolvent or spectral surrogate（G6） |
| 128. smooth multi-hop path mass | NEW/B | K-step sparse matrix-vector propagation（G6） |
| 129. soft shortest path | NEW/B | soft Bellman-Ford with logsumexp, fixed hops（G6,G9） |
| 130. bridging-node / `BRIDGE_MATRIX` | PL/P | 3-body edge intersection; use smooth edge weights（G2,G6） |
| 131. graph diffusion coordinate | NEW/B | fixed sparse Chebyshev polynomial filter（G6） |

**谱梯度注意**：若 A 为对称矩阵、λmax 单特征值，`dλmax = vᵀ (dA) v` 可廉价求导；但 SPRINT 还用了特征向量分量，需要处理 `dv` 的线性响应/隐式求导。接近简并和连通分量变化时不能假设梯度稳定。`DFSCLUSTERING` 的离散标签属于诊断结果，不是可以自动加力的连续 CV。

### H. 空腔、孔道、界面、膜、空间场（17 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 132. `INSPHERE` occupancy | PL/B | smooth membership to sphere + sum（G1,G8） |
| 133. `INCYLINDER` occupancy | PL/B | axial/radial switched membership（G1,G8） |
| 134. `AROUND` region count | PL/B | moving-frame local coordinate transform + smooth mask（G1,G8） |
| 135. `CAVITY` region count | PL/B | reference 4-point local frame + local filter（G1,G8） |
| 136. spherical shell occupancy | NEW/B | difference of smooth radial windows（G2,G8） |
| 137. pore axial density profile | NEW/B | B-spline bins along pore axis（G1,G8） |
| 138. pore minimal radius soft proxy | NEW/B | sampled axial points + soft nearest-wall metric（G2,G8,G9） |
| 139. pore dewetting collective coordinate | NEW/B | smooth pore-water occupancy integrated over z（G2,G8） |
| 140. pocket occupancy field | NEW/B | spatial Gaussian/compact kernels evaluated on small grid（G8） |
| 141. pocket/cavity volume soft proxy | NEW/B | smooth union occupancy over voxels, sum empty volume（G8） |
| 142. soft SASA proxy | NEW/B | quadrature sphere points and smooth occlusion; explicitly approximate（G2,G8） |
| 143. solvent exposed hydrophobe area | NEW/B | per-atom soft SASA weighted by hydrophobicity（G2,G8） |
| 144. protein–protein interface exposure proxy | NEW/B | loss of soft SASA on forming complex（G2,G8） |
| 145. bilayer thickness | NEW/B | per-leaflet headgroup smooth mean-plane fit（G3,G4） |
| 146. lipid local order parameter S_CD | NEW/B | bond-vs-normal projection², per-lipid reduction（G1,G3） |
| 147. membrane curvature | NEW/P | local surface-fit / height-field Laplacian（G4,G8） |
| 148. hydration/ion density around transmembrane pore | NEW/B | axis-specific bins and group occupancy（G2,G8） |

**明确不声称**：hard SASA、hard Voronoi cell topology、exact largest cluster、hard min pore radius 在切换时一般非光滑。上述 smooth 版本是新定义，不能与硬版本逐值比较后声称物理等价。

### I. 实验量、外部场和物理可观测量（16 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 149. FRET efficiency | PL/B | `1/(1+(r/R0)^6)` pair VJP（G1） |
| 150. NOE r⁻⁶ sum / effective distance | PL/B | stable powered-distance pair reductions（G1,G3） |
| 151. PRE distance dependence | PL/B | weighted r⁻⁶ + model-specific dynamics parameters（G1,G3） |
| 152. RDC | PL/B | bond orientation relative to alignment tensor（G1,G3） |
| 153. PCS pseudo-contact shift | PL/B | tensor quadratic angular term / r³, center model（G1） |
| 154. J-coupling (Karplus) | PL/B | cosine torsion polynomial and VJP（G1） |
| 155. chemical-shift surrogate | PL/NEW/P | fixed local geometry approximator, numerical model validation（G1,G11） |
| 156. SAXS intensity | PL/B | Debye pair sum across q or FFT/coarse-grained approximation（G2,G8） |
| 157. SANS intensity | PL/B | contrast-weighted scattering / similar q kernels（G2,G8） |
| 158. cryo-EM density agreement | PL/P | atom Gaussian splat + map interpolation, map/solvent convention（G8） |
| 159. map cross correlation | NEW/B | grid dot products / normalization + spline VJP（G8） |
| 160. electron density / electrostatic field projection | NEW/P | grid sampling; if PME-based need engine-consistent potential field buffer（G8） |
| 161. local Debye-Hückel charge proxy | NEW/B | screened pair sum (not PME electric potential)（G2,G3） |
| 162. `ENERGY` / external energy proxy | PL/P | native engine supplied energy and corresponding derivatives, not reimplemented CV（G11） |
| 163. structure factor S(q) at selected q | NEW/B | complex Fourier density accumulation, phasor VJP（G8） |
| 164. dipole moment orientation along laboratory field | NEW/B | charge position reduction with meaningful origin/image contract（G0,G3） |

**物理约束**：FRET/NOE/PRE/SAXS 实验信号可能是时间、取向或 ensemble 平均。瞬时结构函数与实验可观测量之间可能存在明显 model mismatch。`SAXS` 的精确 Debye 求和为 `O(QN²)`，不是所有体系都值得每个 MD step 运行；Q 值少、稀疏/粗粒化体系时更合适。

### J. 排列不变、ML/等变描述符（17 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 165. PIV typed pair-distance fingerprint | PL/P | pair switch → stable segmented sort → reference distance（G2,G5） |
| 166. multiple-PIV-path progress | PL/P | batched PIV + path softmax/metric（G5,G10） |
| 167. sorted nearest-neighbor shell fingerprint | NEW/P | per-center top-k / stable bitonic and VJP（G2,G5） |
| 168. permutation-invariant soft matching | NEW/B | Sinkhorn assignment (entropic) with stable VJP（G9） |
| 169. Gaussian environment kernel / smooth overlap | NEW/B | Gaussian pair matching, blocked reductions（G2,G9） |
| 170. symmetry-aware RMSD of identical ligands | NEW/P | discrete match for small groups or entropic OT surrogate（G4,G9） |
| 171. hand-crafted internal coordinate fingerprint | NEW/B | batched pair/torsion feature vector（G1,G3） |
| 172. linear learned CV (PCA/TICA/VAMP) | NEW/B | fused descriptor+matvec（G10） |
| 173. small MLP CV | NEW/B | warp/register fused layers and VJP（G11） |
| 174. DeepTICA / VAMP nonlinear embedding | NEW/B | frozen trained encoder + VJP（G11） |
| 175. Deep-LDA | NEW/B | frozen descriptor encoder / linear scoring（G11） |
| 176. GNN message-passing CV | NEW/B | fixed hop count, CSR neighbor edges + scatter/gather（G6,G11） |
| 177. E(3)-equivariant frame descriptor | NEW/B | spherical harmonics tensor products + invariant output（G7,G11） |
| 178. radial basis / Behler–Parrinello symmetry functions | NEW/B | pair + triplet radial/angular neighbor reductions（G2,G7） |
| 179. differentiable histogram / KDE features | NEW/B | compact B-spline or Gaussian soft bins（G3,G8） |
| 180. learned kinetic reaction coordinate | NEW/B | external offline kinetic model, frozen inference and force tests（G11） |
| 181. neural committor approximator | NEW/B | trained probability function; physically check against shooting tests（G11） |

### K. 化学反应、配位变化、定制反应坐标（13 种）

| CV | 来源/导数 | GPU 算法 |
|---|---|---|
| 182. forming–breaking bond order difference | NEW/B | two smooth bond switches and subtraction（G1） |
| 183. proton-transfer coordinate | NEW/B | donor-H distance minus acceptor-H distance（G1） |
| 184. proton sharing / Zundel coordinate | NEW/B | two bond distances + H-bond alignment（G1） |
| 185. reaction progress via contact difference | NEW/B | weighted difference between reactant/product contacts（G2,G3） |
| 186. metal ligand-exchange coordinate | NEW/B | coordination to leaving vs incoming donor（G2,G3） |
| 187. ligand–receptor desolvation progress | NEW/B | pocket hydration + bound contact product（G2,G3） |
| 188. conformational gating coordinate | NEW/B | gate-opening distance × cavity occupancy smooth composite（G1,G8） |
| 189. solvent collective coordination | NEW/B | weighted local solvent network around reaction center（G2,G6） |
| 190. tetrahedral intermediate geometry | NEW/B | center bond-order + donor angle/planarity（G1） |
| 191. low-dimensional string progress | NEW/B | smooth distance to reaction-path anchor features（G10） |
| 192. catalyst/restraint handedness | NEW/B | signed scalar triple product normalized with ε（G1） |
| 193. site-specific redox charge proxy | NEW/P | requires electronic state/charge input, cannot derive from bare coordinates（G11） |
| 194. path-likelihood CV | NEW/P | frozen learned likelihood with meaningful normalization and VJP（G11） |

至此，已列 **194 个候选**，其中许多是数学 primitive 的不同组合，而不是 194 个独立 CUDA kernel。`PL` 不代表所有条目完全复刻 PLUMED 语义；凡标 `NEW` 的定义均需要单独写物理 contract。

## 3. 六个最值得挖的 GPU 算法：实现级设计

### 3.1 Native hydration：warp-per-water + prefix/suffix product

**现状**：全部对原生路径、窗口外梯度计算跳过、可选邻居位图已实现（§0）。下列球形预筛等仍是候选，不覆盖当前已采用的实现。现有 `backends/torch/hydration.py` 全量计算 `W×L`，HSP90 记录约 `W=16549, L=25`，约 413,725 个 pair。原定义：

\[
N_h=\sum_i\left(1-\prod_{j=1}^{L} q_{ij}\right),\qquad
q_{ij}=1-S(r_{ij}),\qquad q\in[0,1].
\]

在 `[r_on²,r_off²]`，设 `t=(r²-r_on²)/(r_off²-r_on²)`，使用 `q=t³(10−15t+6t²)`；两侧分别钳为 0 和 1。这样 `dq/dr²=30t²(1−t)² / (r_off²−r_on²)`（窗口外为 0）。

**直接梯度，不需要 log / exp、没有除以零：**

\[
\frac{\partial N_h}{\partial r_{ij}^{2}}
=-\underbrace{\left(\prod_{k\ne j}q_{ik}\right)}_{P_{ij}}
\frac{dq_{ij}}{dr_{ij}^{2}}.
\]

- `L ≤ 32` 时一个 warp 处理一个水氧，32 lanes 各对应一个溶质原子；按 lane 做 *inclusive prefix product* 和 *suffix product*（`__shfl_up_sync` / 逆序扫描）。`P_ij` 是前缀（不含 j）乘后缀（不含 j）。
- `L > 32` 时按 tile 层级做扫描，并在 block 内计算各 tile 的总乘积，或分配多个 warp + 两级扫描。
- 先按 bounding sphere + triclinic PBC 距离挑出绝对有可能位于 `r_off` 范围内的水，减少数据量；只有在能够证明包含所有有效 pair 时才称之为 *exact*。
- 一个水的梯度先写入 `(water,solute)` edge slots，之后 CSR gather 到原子力；不使用无序浮点原子力 atomic。
- `q=0` 时 `dq/dr²=0`，prefix/suffix 不会出现 `0/0`；有多对极近距离时仍能正确得到饱和零梯度。
- 浮点计算不保证与原来的 `exp(sum(log(max(q,floor))))` **逐位相同**。这是新数值实现：必须用数学参考比较值/力，再检验力路径下 checkpoint replay；若要跨引擎 bitwise 等价，不能改 reduction 顺序。

**benchmark 维度**：`L=1,8,25,64,256`；`W=1k,16k,64k`；低/高口袋占据；`r_on`、`r_off` 附近；全量 vs 球形筛 vs cell list；精确 full-pair fallback；不同 GPU（2080 Ti / 5090 / H200）。

**最小 CUDA 伪码**：

```cpp
// Each warp handles one candidate solvent atom i; lanes represent solute j.
q[j] = compact_quintic_q(r2(water[i], solute[j]));
dq[j] = compact_quintic_dq_dr2(r2);
left[j]  = product(q[k], k < j);   // warp prefix exclusive
right[j] = product(q[k], k > j);   // warp suffix exclusive
Pi = product(q[j]);
water_value[i] = 1.0 - Pi;
edge_dN_dr2[i,j] = -(left[j]*right[j])*dq[j];
// edge_force slots from 2*(solute[j]-water[i])*edge_dN_dr2
// deterministic CSR gather + dB/dN_h, not atomicAdd(force).
```

### 3.2 Exact neighbor-pair backend：不要让 sparse optimization 改 CV 定义

**现状**：MOLINK 提供 OpenMM cutoff 邻居对超集，hydration 通过位图保留全部对版本的乘积与归约顺序，已测值／力逐位一致。openmm-ES 本轮没有自建 cell list；下列自建空间索引和 Verlet 方案留作后续候选。是否适用于新 CV 要单独核对 cutoff、PBC、对顺序、容量和恢复。

对 compact-support 的 `S(r)` 可用 `r_off` 精确剪枝。建议分三条路径：

1. **Small `L` / few candidates**：先计算溶质的 periodic bounding sphere；水到中心距离的下界排除无效水，随后 water-warp 精确计算所有 25 个配体原子，免去 cell list 的建表成本。利用 periodic metric 的三角不等式；所有溶质原子和中心必须以相同的成像约定计算 `R`。
2. **Large system many CVs**：cell bins → count → exclusive scan → stable scatter（atom ID 排序）→ 对应 pair candidate。重用同一 neighbor engine 的索引，但各个 CV 仍按自己的 cutoff 重新过滤。
3. **Verlet**：可缓存，要求 `skin` 位移界、box 变化界、重建时序、所有动态状态进入 checkpoint；或保持每步无状态生成。否则不能满足 strict replay；溢出必须 device fail flag 或 full exact fallback。

**不能做的“优化”**：coordination 目前没有有限 cutoff 时，把远距离 rational-switch 项全裁掉。即使每项很小，总和也可能不是小数值，特别是 4e5 个 pair。可以提出截断误差上界并作为 **另一个近似 CV** 开关，但不得冒充等价结果。

### 3.3 Native RMSD family：把一项修复变成三个 CV 引擎

**现状**：RMSD、gyrate、PATHMSD 已实现；secondary OPTIMAL / SIMPLE 是下一个消费者。当前 native 求解器为融合在 MSD kernel 内的 double cyclic Jacobi，最多 10 轮、非对角项全零时早停；等权／非等权共用。QCP 和其他布局是候选，未采用。实现细节以 `docs/archive/design_molink_leg.md` §3.1 和源码为准。

- **common covariance**：一次遍历坐标得到 alignment weighted center、3×3 covariance、二阶矩；reference 的中心、norm 预处理常驻 GPU。
- **same normalized align/displace weights**：4×4 quaternion matrix 上求最优 eigenvalue/eigenvector。只需值可走 QCP 特征值快速路径，需求力则从 quaternion 获得旋转矩阵并使用驻值原理；注意 `RMSD=0` 的非光滑归一化，优先允许 squared MSD。
- **different align/displace weights**：最优旋转由 `w_align` 决定，真实距离由 `w_displace` 决定；必须保留 `dR/dx` 项。用 symmetric 4×4 eigenvector perturbation，或通过 implicit differentiation 的小线性系统完成。不要错误套用等权重梯度。
- **PATHMSD**：不同 reference frame 维度上并行一个 CTA/frame，得到 `d_k` 和 `∂d_k/∂x`；稳定 `logsumexp` 组合 s/z；一次加权 VJP 到全局梯度。
- **secondary optimal/simple**：30-atom segment per CTA，与 PATH 共用 Quaternion/Jacobi + adaptive residual 复核；pairwise segment filtering 与现有 `ssKernel` 复用。
- **低 RMSD 精度策略**：避免两个大二阶矩相减损失有效位；对 `RMSD²` 小于阈值的块，利用求得的 R 显式累加对齐残差；mixed coords 已受 float32 限制，不能用 FP64 运算冒充坐标有 FP64 信息。

**求解器选择**：4×4 symmetric Jacobi（稳健参照）；QCP/Newton（快路径，重根/数值失败回退）；fixed-sweep Jacobi（GPU graph 友好）；有 warm start 可用但其状态必须符合 checkpoint 语义，不建议首版。

### 3.4 PIV：stable segmented sort + permutation-aware VJP

PLUMED PIV 对各 atom-type block 的 pair-switch descriptor 进行排序，然后与 reference PIV 比距离；PLUMED 可选 `PRECISION` 的 counting sort 方案。实现需区分两种模式：

- `plumed_compatible`：完全按该版本的块选择、switch、量化/排序、reference、`SFACTOR`、`NLIST` 和 tie rule；尤其 quantization/梯度不可自作主张。
- `continuous_piv`：连续浮点 descriptor，稳定 radix sort（key 包含原 atom-pair ID 使 tie 顺序确定），排序保留 `permutation index`，对被选中的 pair 值按排序后的值的导数 backprop；排序置换改变时 CV 通常只是分段光滑。
- **small blocks**：warp-local bitonic sort；**large blocks**：block radix + merge 或 CUB segmented sort，之后稳定 reduction；reference 向量预排序常驻 device。
- 对排序 ties / 交叉配置：输出稳定 tie-break，报告梯度可能不唯一；若需连续分配，另立 `soft-PIV`（Sinkhorn/OT），不要称为 PIV 数值等价。

### 3.5 SPRINT / spectral graph：GPU SpMV + eigengap gate

令 `A_ij=σ(r_ij)` 为对称、非负、加权邻接矩阵，PLUMED 的 SPRINT 变量为 `s_i = √N λmax v_i`。GPU 路线：

- 建 CSR，从 contact graph 直接复用，而不是展开 `N×N` 稠密矩阵。
- `N ≤ ~128` 的小图可以 one-CTA dense eigensolver；大图用 SpMV power iteration / Lanczos / LOBPCG（根据谱间隔与维度选择）。
- `λmax` 的 VJP：`∂λ/∂A_ij = v_i v_j`（简单特征值）。对于 `s_i`，还要计算 `dv/dA`，可通过投影到 `v⊥` 的线性系统/隐式求导，而不仅是用 `v_i v_j`。
- 若 adjacency 可约、主特征值重复、两个分量大小接近，Perron vector 不唯一/梯度不稳定；检测 gap 并拒绝不可靠 bias，或采用新的 smooth spectral statistic。不可用“把 eigenvector stop-gradient”假装正确。
- λ₂(Laplacian)、soft cluster、percolation 不能默认为 SPRINT 的变种：必须另立指标及有限差分验证。

### 3.6 Q6 / SOAP / local crystal：同一套 harmonics

对原子 i 和其邻居 j，

\[
q_{lm}(i)=\frac{\sum_j w(r_{ij})Y_{lm}(\hat r_{ij})}{\sum_jw(r_{ij})},
\quad Q_l(i)=\sqrt{\frac{4\pi}{2l+1}\sum_m |q_{lm}(i)|^2}.
\]

- `l=1,3,4,6` 用专用小阶解析多项式或稳定的球谐递推，避免每条边反复计算通用 trig；两种实现需数值对拍。
- 同一边算 `r`, `rhat`, `w`, `dw/dr`、全部 `Y_lm` 和其 Cartesian derivatives；一次邻域循环输出多个 l 的 q_lm。
- `LOCAL_Q4/Q6` 在 neighbor graph 上再做一次 smooth weighted average，复用 CSR。
- SOAP 是 radial basis × spherical harmonics 的密度展开，power spectrum 为系数 contraction；可先做 4/6 阶简化版，再扩展 l_max 和 n_radial。不要把 SOAP、ACE、Q6 的规范/归一化混成一个物理定义。

## 4. 第二梯队也需要的 6 种 GPU 核心技术

1. **RNA eRMSD**：三锚原子定义 base frame，生成 frame-local relative vectors，smooth cutoff 后比较 reference；frame 的转动导数必须明确处理（不能把旋转固定），否则 forces 错。
2. **Smooth occupancy / ion assignment**：对多个同种离子使用 `logsumexp` / entropic assignment 免去 hard nearest-ion 的跳变；如果用户要求严格一个离子最多占一个 site，使用有限容量 soft assignment 而不是简单 site 独立求和。
3. **Pore and cavity grids**：体素贡献用平滑占据概率，`V=ΔV∑(1−occupancy)`；严格几何 SASA 和体积是另一数学定义。小 pocket 用直接可微 Gaussian splat，巨大网格再谈 FFT。
4. **SAXS/SANS**：少量 q 上 direct Debye pair kernel，`I(q)=∑_{ij} f_i(q) f_j(q) sinc(qr_ij)`，近 `qr=0` 用 series 稳定；大量 q 或大体系的 FFT/CG 是近似或另一精度路线。
5. **Neural CV**：训练在离线完成，运行时只用冻结 encoder + analytic VJP；对于 小网络，寄存器/warp fused，比 PyTorch 通用逐 op 更合理；深网络可走 Tensor Core 但单 walker 低 batch 可能不划算。
6. **Composable VJP**：CV 组合如 `s = F(contact, χ, hydration, ion)`，先算各子值，再用链式法则生成各子上游导数，最终按 atom CSR 汇总。不要每个复合 CV 重算共享的 pair distances。

## 5. 从“很多 CV”升级成 composable CV graph

### 5.1 建议统一的 IR（不是直接修改 MOLINK ABI）

上层声明：

```text
CVGraph {
  inputs:    atom selections, masses, charges, box, reference buffers
  nodes:     gather | mic | geometry | pairs | neighbors | reduce | align
             | soft_assign | graph_spectral | harmonic | grid | nn | compose
  outputs:   CV scalars/vectors with units, periodicity, derivative policy
  bias:      harmonic | wall | tabulated_meta/opes/eABF | other method
  contracts: semantic_version, precision, deterministic, PBC, overflow
}
```

降低成 CUDA 执行计划时按 **共享 feature** 而不是按 CV 名字融合：

```text
                               ┌── coordination ─┐
OpenMM positions ─> pair list ─┼── hydration ─────┼─> CV scalar/vector
                      │        ├── HB network ──┤           │
                      │        └── Q6 / SOAP ───┘           ▼
                      ├── torsions / geometry ─────────> bias table
                      ├── batched RMSD ────────────────> dB/ds
                      └── graph sparse eigensolver           │
                                                            ▼
                   sparse local VJP ─> deterministic atom gather ─> forces
```

至少把 `Value`, `VJP`, `Bias` 分成编译单元：CV 不用自己知道 MetaD/eABF 等方法，方法也不能假设 CV 只有直接原子几何形式。**只有当真实 kernel profiler 表明一个 kernel 的开销成为问题后才进一步 fuse**；当前通用 `geomBiasKernel` 单线程虽然不理想，却可能在少 CV 时比复杂调度便宜。

### 5.2 ABI 内核模块推荐分组（设计，不是已经存在）

| 模块 | 依赖 primitives | 先做哪个 |
|---|---|---|
| `ost_cv_spatial` | G0, G2, G3 | neighbor, hydration, sphere/cylinder, salt bridge |
| `ost_cv_align` | G0, G3, G4, G10 | RMSD, PATHMSD, secondary optimal/simple |
| `ost_cv_order` | G2, G3, G7 | Q4/Q6, local order, crystal template |
| `ost_cv_perm` | G2, G5, G9 | PIV, kNN fingerprint, soft assignment |
| `ost_cv_graph` | G2, G6 | weighted adjacency, SPRINT, spectral scalar |
| `ost_cv_rna` | G1, G2, G4 | eRMSD, stacking, base pairing |
| `ost_cv_field` | G2, G8 | pore density, cavity, SAXS, experimental map |
| `ost_cv_ml` | G7, G10, G11 | small fixed inference and VJP |

模块分开是 *源代码与构建组织建议*，不是要求一次 OpenMM Force 可自动装载 8 个模块。后者受当前 MOLINK `abi.module` 的装载语义约束，需在实现时确认。如仍是一 Force/one module，可保留多个 Forces 或开发 host 侧 feature compilation；不得假定额外 launch 和 buffer 已经免费。

### 5.3 避免 194 个配置分支的 schema

每个 CV 注册四部分：

```yaml
name: pocket_hydration
kind: hydration
atoms:
  solvent: [water_O_index_list]
  solute:  [ligand_heavy_index_list]
parameters:
  r_on_nm: 0.325
  r_off_nm: 0.375
semantics:
  version: hydration-quintic-r2-v1
  pbc: minimum_image
  output: scalar
  differentiability: analytic
  deterministic: true
execution:
  provider: molink
  algorithm: warp_product_exact
  spatial: auto_exact   # not permissive top-k
  overflow: full_pair_fallback
```

此例是**提案格式**，不是仓库已支持的 `CVSpec` YAML；`[water_O_index_list]` 是占位符。现有 runtime/api 语义保持不变，新增后端分支需显式校验，不能静默 fallback 到 TorchForce。

### 5.4 执行图与动态状态：独立于 CV 数量的路线

这里分别管理 CV 数学依赖图、MOLINK 任务／缓冲区依赖、CUDA 可执行 Graph。当前已有 COMBINE 链式回力、部分共享条目和固定地址 scratch；统一 IR 编译器与原生 Graph replay 仍属设计。

新增路线的对象是当前模块的重复工作：先找共享 pair / reference / group 条目的实际重复，再决定是否抽象或融合；不预先新建通用编译框架。Graph 捕获范围先限于力模块，只有时间线支持时才扩大。

若试验 CUDA Graph，需要同时验证：新坐标和 box、按值 global 参数、表值及地址变化、邻居重建／原子重排、restart 后的缓冲区重建。11-03 的独立模块实验已观察到捕获后的按值 globals 保留旧值，不能只测固定输入 replay。Graph on/off 与 fusion 前后分别消融，计入 capture、update、重捕获和完整 Job 成本，保持 D1 / strict 的原有生效时序。

验收模板与性能采用条件见 `docs/archive/PAPER_POSITIONING_2026-11-06.md`；Graph 收益不作为当前已实现功能的发布前提。

## 6. GPU 精度、可微性、状态的验收矩阵

### 6.1 数值规则（所有 CV 一视同仁）

1. **值与力都要测**：`value`、`dCV/dx`、`E_bias`、`F_bias` 四层分别比较。`dCV/dx` 可以对多数单帧 smooth case 用有限差分验证；只比 bias 能量是不够的。
2. **float32 输入约束**：目前 MOLINK force ABI 输入是 float32 坐标；double reduction 改善累加误差，但不恢复输入中失掉的信息。不要把与 TorchForce-double 的差异强行要求在 double ulp 内。
3. **PBC**：分别测 non-PBC、orthorhombic、triclinic、跨分子成像，尤其是 near half-box 的最小镜像和 group chain 方案。
4. **梯度边界**：角度共线、零距离、RMSD=0、重特征值、PIV ties、滑动候选表变化、smoothing boundary `r_on/r_off` 都单独构造 case。
5. **deterministic replay**：同一份 device coords 的反复 kernel 调用；插入其它 coords；不同顺序创建 Context；run/restart/crash-resume 严格重播。不要期望 `atomicAdd` 结果自然逐位一致。
6. **neighbor overflow**：候选上限达到或超出时必须显式 fail 或 exact fallback；不允许静默返回截断的 CV 和 force。
7. **gradient mode**：区分数值可导、分段可导、仅诊断；离散 cluster label / exact hard min 不应该自动进入 force pipeline。
8. **unit contract**：坐标 nm、角度 rad、reference frame、Gaussian宽度、logsumexp β 和相应能量尺度明确进入 identity/checkpoint。
9. **same input ≠ same PLUMED definition**：例如当前 repo 对 coordination 的 switch 和 PLUMED 默认伸展方式有差别；对拍之前必须完全统一函数，或者标明仅性能可比。
10. **no hidden host sync**：kernel/driver trace 证明无同步读回，避免把 `torch.Tensor.item()` 或 CPU eigensolve 经另一个 wrapper 偷偷带回来。

### 6.2 需要跑的规模和机器

| 族 | Benchmark scaling | 指标 |
|---|---|---|
| small geometry | 1, 8, 64, 256 CVs | launch overhead、`geomBiasKernel` 固定容量上限 |
| neighbor hydration | W=1k/16k/64k, L=8/25/64 | pair 数、build vs evaluate、ns/day |
| coordination | 1k/1e4/1e5/4e5/1e6 pair，稠密与偏斜 degree | block reduce、atom gather、额外显存 |
| RMSD/PATH | N=30/200/2k/20k, refs=1/8/64/256 | value/gradient/sorted eigensolver stability |
| PIV | atom types=2/4/8, blocks 128～1e6 values | sort latency、tie policy、force scatter |
| Q6/SOAP | 1k/10k/100k atoms, mean neighbors 4/12/32 | neighbor traversal、harmonic eval、VJP |
| graph | N=32/128/1k/10k nodes, gap wide/narrow | eig iterations、gap、gradient reliability |
| SAXS | Q=4/16/64, atom coarse-grain 100/1k/10k | approximate-vs-direct accuracy and walltime |

当前项目性能验收使用已授权的 4090 / 5090；2080 Ti 用于正确性和瓶颈定位，H200 留作可选扩展，不纳入近期必做。每张卡记录 `compute capability`、precision、CUDA toolkit、驱动、编译 PTX/SASS、GPU occupancy；**不同卡的绝对数字不能直接用来评价算法改动**。`ns/day` 在固定 MD integrator、同一 System、同一温控/步长下比较。分别报告 *raw kernel*、*CV+gradient*、CV／bias 增量、积分循环和 *full Job wallclock*。本路线不授权占卡。

### 6.3 性能判断：优先减少 work 和 kernel launch，再动精度

目前现有 pair v3 已把 1e5 pair 增量从 ~0.147 降到 ~0.019 ms；下一步优化不一定来自多开线程。对小 CV：减少 launch/数据重读；对大 CV：邻域无损剪枝、压缩中间梯度、improve load coalescing、CSR row balancing；对 spectral：减少 SpMV 次数并控制误差。对 RTX 5090，不应默认 **FP64 per-pair** 是最优；浮点输入的 FP32 + FP64 block partials + 固定树通常是一个可测试的混合精度候选。对严格科学精度和 deterministic 需求，选定一种实现再锁住算法/归约顺序。

## 7. 按真实价值而不是名字数量排开发顺序

| 优先级 | 目标 | 依赖 | 为什么值得做 | 闸门 |
|---|---|---|---|---|
| P0-a | Native `hydration` + warp-product VJP | G0,G2,G3 | 现有 HSP90 使用场景且 Torch 路径 4.1e5 pair | 与现有数学定义数值/力对拍、溢出检测、真实 OPES |
| P0-b | group COM/CENTER、gyration、COMBINE | G0,G1,G3 | 小工作量补齐大量基础 CV，不被单原子点限制 | 质心、质量、PBC、force distribute |
| P0-c | Native RMSD same weights + general weights | G3,G4 | 开启 PATHMSD 和 secondary optimal/simple | 4×4 eigengap/near-zero/weights 以及 PLUMED 原义 |
| P1-a | Native PATHMSD + batch align | G4,G10 | 多参考 frame CV 高价值 | stable logsumexp，梯度与 PLUMED |
| P1-b | neighbor engine proper | G2,G3 | hydration、晶体、graph、contacts 复用 | exact/no silent truncation/restart |
| P1-c | Q4/Q6 + local averaging | G2,G7 | 开启晶体、成核、膜局部序参量 | rotational invariance、force finite diff |
| P2-a | PIV typed sorting | G5 | GPU 排序类 CV，算法结构新 | ties、quantized vs continuous mode 分开 |
| P2-b | RNA eRMSD + base stacking | G1,G4 | 高价值新研究体系 | base-frame VJP 和 PBC |
| P2-c | SPRINT λmax / spectral | G6 | 可微图 CV 能力 | eigengap gate、可信 forces |
| P3-a | smooth pore / cavity / SASA | G8 | 溶剂门控和疏水空腔 | grid convergence、定义区别 |
| P3-b | SAXS/FRET/NOE/RDC | G8,G1 | 实验约束类 CV | ensemble/instantaneous 意义分离 |
| P3-c | SOAP/ACE + frozen ML CV | G7,G11 | 能构建下一代 CV 特征库 | gradient 、模型域外检测 |

上表保留族间长期优先级；2026-11-13 的近期状态和顺序如下。首批 COM/GYRATION、hydration、RMSD（含非等权）和 PATHMSD 已落地，A5 已有 hydration 接入。（2026-12-07：模块现为 0.8.22；A4、A6 已完成，E1 接口缺口已补；当前状态与顺序见 `docs/STATUS.md`、`docs/CONSTRUCTION_PLAN_2026-12-07.md`。下图和下表保留 11-13 的规划，已完成处在格内注明。）

```mermaid
flowchart TD
    Current["0.8.0（11-13）：几何 / 组点 / pair / DRMSD / RMSD / hydration / PATHMSD"]
    Current --> A4["A4：secondary OPTIMAL / SIMPLE（0.8.1 已完成）"]
    Neighbor["A5：MOLINK 邻居对 + hydration 消费者已完成"]
    Neighbor --> A6["A6：Q4/Q6（0.8.2–0.8.5 已完成）"]
    A4 --> Later["后续按需求选 PIV / eRMSD / SPRINT / fields / ML"]
    A6 --> Later
    Current --> E1["并行收尾 E1：统一入口 / 证据 / 版本"]
    Current --> E2["条件优化 E2：共享计算 / 原生 CUDA Graph"]
```

| 路线 | 近期任务 | 完成依据／范围 |
|---|---|---|
| A4 | 接续已有 MSD 原语，补 secondary OPTIMAL / SIMPLE | 新 CV 值、VJP、E/F、PBC、恢复、代表性同卡计时；当前未开工（2026-12-07：已完成，0.8.1） |
| A6 | Q4/Q6，先冻结所选版本的邻居权重、归一化、零邻居与 LOCAL 定义 | A5 的接口可用；需验证角向导数和消费者对接口的适用性，不能沿用 hydration 验收代替（2026-12-07：已完成，0.8.2–0.8.5） |
| E1 | 汇总当前证据、固定模块与底座版本；搭论文框架并确定应用选题 | 11-13 用户授权框架，明确应用体系尚未决定；入口 `paper/manuscript.md`，本轮不安排应用计算（2026-12-07：应用体系已定为 PTP1B） |
| E1 接口缺口 | 设计并补齐 `api.Job` 对邻居模式的显式配置，或文档明确现有底层调用方式 | 当前只在 `PathAMolink` / `PathBMolink` 提供 `hydration_neighbor_list`；默认关，普通 `run:` 尚未暴露。未实施自动选择（2026-12-07：已补，`run:` 可设 `hydration_neighbor_list` / `steinhardt_neighbor_list`，见 `src/om_sampling/runtime/api.py`、`docs/archive/design_api_neighbor_list.md`） |
| E1 覆盖缺口 | RMSD/PATHMSD 的独立 driver 力对照、组点／gyrate 计时和受影响的 runner 组合 | 使用现有 PLUMED 构建；缺 action 时不重编。按具体交付范围选检查，避免重复全量验收 |
| E2 | 先定位 RMSD OPTIMAL 的额外成本、邻居转换固定成本，再决定共享计算／Graph 实验 | 同一实现消融，按 §5.4 处理动态状态；没有瓶颈和收益证据时不扩展实现 |
| P2 / P3 | 保留排序、谱、核酸、场、实验量和 ML 等长期族 | 由具体科学需求、接口可用性和验收成本选择；不把 194 项当近期全实现指标 |

本次整理只更新文档。A4 / A6 / E1 接口 / E2 的代码与计算依然按现有项目授权执行。

## 8. 具体复用矩阵：一次邻域扫描能喂多少 CV

| 共享中间量 | 使用者 | 计算时的限制 |
|---|---|---|
| Atom→neighbor CSR | contact, hydration, coordination (with cutoff), Q6, SOAP, Hbond | 各 CV 使用各自 cutoffs，物理邻居 ≠ 任意 switch 原始数学项 |
| Pair displacement `(dx,dy,dz,r2)` | distance, contact, ion, salt bridge, local density, soft SASA | MIC 和组坐标语义完全一致 |
| Donor/acceptor donor-H-A angles | Hbond graph, water bridge, base pairing, protein backbone | H 原子可能隐式，需要声明推导模型 |
| Quaternion covariance | RMSD, multi-RMSD, PATHMSD, secondary optimal, domain orientation | reference weights/PBC/fit sets 可不同，不能任意共享 |
| harmonic coefficients `Y_lm` | Q4/Q6, local order, SOAP/ACE, equivariant NN | l, radial support, tensor norms, parity 对齐 |
| sorted pair signature | PIV, kNN radial shell, permutation matching | tie/quantization/sort domain 要兼容 |
| sparse adjacency A | SPRINT, degree, graph cycles, soft clusters, connectivity | adjacency weights 可能不同，不允许无依据复用 |
| hydrated pocket occupancy | desolvation, ion-coupled activation, pocket gating | 需明确是*同一*水合数定义 |

## 9. 外部参考与仓库文件（便于逐算法审查）

### Repo verified

- `https://github.com/Cedrus810/spilopelia/blob/main/README.md`
- `https://github.com/Cedrus810/spilopelia/blob/main/src/om_sampling/spec/cv.py`
- `https://github.com/Cedrus810/spilopelia/blob/main/src/om_sampling/backends/torch/rmsd.py`
- `https://github.com/Cedrus810/spilopelia/blob/main/src/om_sampling/backends/torch/hydration.py`
- `https://github.com/Cedrus810/spilopelia/blob/main/src/om_sampling/backends/molink/ost_geom_bias.cu`
- `https://github.com/Cedrus810/spilopelia/blob/main/src/om_sampling/runtime/molink_force.py`
- `https://github.com/Cedrus810/spilopelia/blob/main/docs/rmsd_path.md`
- `https://github.com/Cedrus810/spilopelia/blob/main/docs/archive/design_neighbor_hydration.md`
- `https://github.com/Cedrus810/spilopelia/blob/main/experiments/2026-11-07_molink_coordination/RESULTS.md`
- `https://github.com/Cedrus810/spilopelia/blob/main/experiments/2026-11-07_metad_coordination/RESULTS.md`

### PLUMED 2.10 documentation checked

- CV index: `https://www.plumed.org/doc-v2.10/user-doc/html/pages.html`
- MultiColvar index: `https://www.plumed.org/doc-v2.10/user-doc/html/mcolv.html`
- Contact matrix / graph: `https://www.plumed.org/doc-v2.10/user-doc/html/contactmatrix.html`
- PIV: `https://www.plumed.org/doc-v2.10/user-doc/html/_p_i_v.html`
- SPRINT: `https://www.plumed.org/doc-v2.10/user-doc/html/_s_p_r_i_n_t.html`
- Q4 (Steinhardt): `https://www.plumed.org/doc-v2.10/user-doc/html/_q4.html`
- RNA eRMSD: `https://www.plumed.org/doc-v2.10/user-doc/html/_e_r_m_s_d.html`
- PATHMSD: `https://www.plumed.org/doc-v2.10/user-doc/html/_p_a_t_h_m_s_d.html`
- SAXS: `https://www.plumed.org/doc-v2.10/user-doc/html/_s_a_x_s.html`
- FRET: `https://www.plumed.org/doc-v2.10/user-doc/html/_f_r_e_t.html`
- ISDB observables: `https://www.plumed.org/doc-v2.10/user-doc/html/_i_s_d_b_colvar.html`

## 10. 明确的结论

- **194 个 CV/descriptor，不等于 194 个 CUDA 实现**。优先做 12 个可组合的 GPU primitive 和一个确定性 VJP/gather 后端，才有规模效应。
- **hydration、general-weight RMSD 与 PATHMSD 已落地**：已有数值／力、恢复和目标卡性能证据；下一步复用现有原语补齐 secondary OPTIMAL / SIMPLE。
- **邻居基础设施已到首个消费者**：MOLINK 提供对表，hydration 已验证；Q6、SOAP、Hbond graph 等新消费者继续各自验证。
- **新增执行与交付路线**：共同中间量、动态参数／表的 Graph 复用、统一入口和版本化证据，与 CV 扩展分开验收。
- **PIV、SPRINT、ML-CV 是第二波算法壁垒**：分别代表排序类、谱类、神经网络类 GPU CV；但 PIV ties、SPRINT eigengap、ML model forces 都需要强验证。
- **不要把离线描述符硬包装成 biased CV**：严格 Voronoi、hard largest cluster、hard nearest、discrete topology 标签未必有可用梯度；可分别提供只读 `diagnostic` 和 *明确改了定义* 的 smooth surrogate。

**文件范围**：本路线图仅提出算法、模块划分、优先级、数值合同和验收建议；没有修改或提交 `Cedrus810/spilopelia` 源码，也没有声称 194 个 CV 已经实现。
