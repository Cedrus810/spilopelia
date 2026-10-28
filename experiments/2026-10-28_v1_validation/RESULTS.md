# 2026-10-28 · V1 工具化包的 181 / fulda 验证（交付报告 §6 待办）

用户 2026-10-28："好了 可以跑验证了"；"fulda 空出来了 你可以玩了"。
范围 = `docs/DELIVERY_2026-10-27_v1_tool.md` §6：A1、A2、V-T2/V-T3 的 ala2 冒烟、plumed / gpu / crash 三组回归。
进程记录 `pids.txt`；全部已结束。

## 汇总

| 项 | 机器 | 结果 | 证据 |
|---|---|---|---|
| plumed 组（`tests/run_matrix.sh plumed`） | 181 | 45 passed / **2 failed**（都是 A1），6 分 18 秒 | `tests/_out/matrix_2026-10-28_151119_plumed.log` |
| gpu + crash 组（`-m "(gpu or crash) and not plumed"`） | fulda（RTX 5090，sm_120，首次） | 44 passed / 2 failed（环境：fulda 无 `mpirun`、plumed4dev 起不来），18 分 8 秒 | `tests/_out/matrix_2026-10-28_fulda_gpu-crash-notplumed.log` |
| 上面 2 个在 181 补跑 | 181 | 2 passed（33 s；hills 对 PLUMED WALKERS_MPI / METAD replay 逐位一致） | `tests/_out/matrix_2026-10-28_181_plumed-rerun-of-fulda.log` |
| A1 | 181 | **失败**（两条，性质不同，见下） | plumed 组日志；`tests/_out/plumed_gyrate_position_ss/driver.log` |
| A2 | 181（2080 Ti） | 全部有限、无报错；**周期性合成蛋白 CUDA 力偏差 3.8e-3（相对）**，见下 | `a2_gpu_smoke.log`，脚本 `a2_gpu_smoke.py` |
| ala2 umbrella（`--windows 0 --steps 2000`） | 181 | **失败**：`umbrella.py` 没把 topology 传给 `Job.from_config` | `ala2_smokes.log` |
| ala2 WT-MetaD `--steps 600 --walkers 3` | 181 | 通过：launcher rc 0，3 个 walker 都到 step 600，3 个 hill，sidecar 正常 BYE | `ala2_wtmetad_w3.log`、`ala2_wtmetad_w3/` |

## 发现

1. **A1-a：PLUMED 输入写错，对照没跑起来。** `plumed driver` rc=-6：`RESTRAINT ... action px has no component named
   px (components: px.x px.y px.z)`。`diagnostics/plumed_driver.py:134` 给 PRINT 的 ARG 做了 position →
   `<name>.<component>` 映射，但 bias 行（生成的 `b: RESTRAINT ARG=rg,rgm,px,pg,...`）没做，引用了裸标签 `px`、`pg`。
   gyrate / position / SS 对 PLUMED 的数值对照因此**一次也没比**。
2. **A1-b：ALPHARMSD 默认参数运行和我们的值不一致。** PLUMED `[0.01269628 0.0086003 0.01468449 0.01058515]`，
   我们（nn=8/mm=12/r0=0.08/d0=0）`[0.01103361 0.00929739 0.01574157 0.01010257]`，max |d| 1.7e-3（约 13%），
   容差 2.2e-12。已核对 PLUMED 源码：默认值确实是 R_0=0.08、D_0=0、NN=8、MM=12
   （`plumed-2.10.1/src/secondarystructure/SecondaryStructureRMSD.cpp:43-56`），BONDLENGTH=0.17 我们也有
   （`backends/torch/secondary.py:31`）。所以差别不在默认开关参数；**原因未查明**。
3. **A2：周期性合成蛋白在 CUDA 上 bias 能量 / 力偏离。** 参考 = 未 freeze 的 scripted 模块在 CPU 上的 float64 autograd。
   - 周期性：Reference 逐位一致；CUDA double / mixed、graphs 开 / 关 都是 rel dE 4.7e-2、rel dF 3.8e-3（与精度无关）。
   - 非周期（zero box）：CUDA double rel dF 7.8e-12，mixed 3.5e-8 —— 正常（10-25 的 zero-box NaN 类没复现）。
   - ala2 PME（gyrate + position）：CUDA double rel dF 1.4e-12，mixed 6.1e-8 —— 正常。
   - 区分性检查 `diag_wrap_invariance.py`（CPU，float64）：每个原子各自 wrap 进 [0, L) 前后的 CV 值差。gyrate /
     position / alpharmsd ≤ 1.6e-15；**antibetarmsd：ab 0.18、abo 0.030、abi 0.056**。
   - 推断（未坐实）：合成体系没有键，CUDA 平台把每个原子当一个分子各自 wrap 后交给 TorchForce，而 antibetarmsd
     对这种整盒平移不变性不成立。能坐实的检查：同一周期体系去掉 ab/abo 后在 CUDA 上重跑，偏差应消失；还没跑。
     真实蛋白（链内有键、按分子 wrap）下会不会触发，取决于链间的整盒平移，也没验证。
4. **ala2 umbrella 示例**：`examples/ala2_phi_psi/umbrella.py:65` 调 `Job.from_config(..., system=, positions=, box=)`
   没传 `topology=prmtop.topology`，`phi:1` 简写在 `cv/selection.py:68` 报 "needs a topology"。CPU 的 tests/api
   只跑了 ala2 loader 路径，没覆盖这个示例。
5. **测试标记漏标**：`tests/metad/test_metad_multiwalker.py::test_hills_vs_plumed_walkers_mpi` 和
   `tests/metad/test_metad_runner.py::test_hills_vs_plumed` 要 plumed4dev + mpirun，但文件只标了 `gpu, crash`；
   在非 181 节点上跑 gpu 组会必然失败。
6. fulda（5090，sm_120，驱动 615.71.09）：openmm_dev（openmm 8.5.2 / torch 2.12.0 cu129）CUDA 平台、TorchForce、
   CUDA Graphs、多 walker / crash 测试全部能跑，44 个通过。耗时 18 分钟里大头是进程启动和 NFS（CPU 组的
   protocol / string_md 也在里面），**不是性能数字**。

## 修复（2026-10-28 下午，181；用户："你先修理去 … 181 debug 修好了再说"）

| 问题 | 根因（区分性检查） | 改动 | 修后验证 |
|---|---|---|---|
| A1-a | 见发现 1 | `diagnostics/plumed_driver.py`：CV → PLUMED 参数名一张表（position → `<name>.<comp>`），bias 行、COMBINE、PRINT 共用 | A1 对照跑起来：gyrate / position ≤ 4.2e-14 |
| A1-b（以及 a / ao / ab 全部偏差） | `_topology_pdb` 用 OpenMM `PDBFile.writeFile`：残基号每条链从 1 重来（B 链 = 1–8），PLUMED MOLINFO 按号查找取到 A 链原子（PLUMED 逐段输出里第 9–11 段 = 第 0–2 段）；TER 记录占一个 serial，B 链原子 serial 全部 +1（手动只改残基号后 PLUMED 报 "atom 111 out of range"） | `_topology_pdb` 手写：serial = atom.index+1，残基号 = residue.index+1（跨链连续），每链后 TER（无 serial） | a 6.9e-18、ao 2.6e-18、ab 8.3e-17；默认开关 run 与我们逐位一致（`tests/_out/a1_after_fix2.log`） |
| abo（antibeta + STRANDS_CUTOFF）3.3e-3 | PLUMED `CUTOFF_ATOMS=6,21` 作为段内 **0-based** 下标（= 两条 strand 中间残基的 CA）用于平移和 cutoff 距离；我们用的 5 / 20（N 原子） | `backends/torch/secondary.py`、`cv/reference.py`：5/20 → 6/21 | abo 6.9e-17；A1 两个测试全过：值 ≤ 1e-14、bias 能量 4.9e-13、力 9.3e-13（`tests/_out/a1_after_fix3.log`）；SS CPU 测试 26 passed；`tests/plumed_driver` 4 passed |
| A2 周期性蛋白 CUDA 3.6e-3 | **坐实**：同一体系只给每条链加 k=0 的键（一条链 = 一个 OpenMM 分子）→ CUDA double rel dF 7.8e-12、mixed 2.9e-7；无键对照仍 3.6e-3。即 CUDA 交给 TorchForce 的坐标按分子 wrap，antibeta 段内是原始坐标差（与 PLUMED 一致），无键时 strand 被拆开。不是 CV 的 bug：真实蛋白链内有键 | A2 脚本加 "chains bonded" 体系（无键体系保留为对照）；contract §1.3 写明前提 | `a2_gpu_smoke.log`（第一次运行留在 `a2_gpu_smoke_run1.log`） |
| umbrella 示例 | 见发现 4 | `umbrella.py` 传 `topology=prmtop.topology` | 181 CUDA 2000 步跑完（`ala2_us_fixed.log`） |
| 标记 | 见发现 5 | 两个函数加 `@pytest.mark.plumed`（文件级仍为 gpu, crash） | `-m "gpu and not plumed"` 收集时两者都被排除 |

**留给用户定（未改）：** PLUMED 只在 `STRANDS_CUTOFF` > 0 时平移第二条 strand（否则对齐原子默认 0, 0，平移为零，
`SecondaryStructureRMSD.cpp:150-151, 306-314`）；我们总是平移。strand 对没被盒子拆开时两者相同（本次所有对照帧都是这样）；
被拆开时 PLUMED 用拆开的原始坐标，我们的值与 image 无关。要严格对齐 PLUMED 还是保留现状，由用户定。

## 试验：antibeta 平移对齐 PLUMED（用户 2026-10-28："先对齐看看？"）

改动（当前代码即此状态；改前文件存为 `secondary.py.before_align`、`reference.py.before_align`）：第二条 strand 的平移
只在 `strands_cutoff` > 0 时做（PLUMED 行为）；NOPBC 偏离不变。

| 检查 | 对齐前（总是平移） | 对齐后 |
|---|---|---|
| A1 紧凑帧 vs PLUMED（ab / abo / abi） | ≤ 8.3e-17 | ≤ 8.3e-17（A1 + SS CPU 28 passed，`tests/_out/ss_after_align.log`） |
| B 链整体平移 +6 nm x（同一 PBC 构型），ab（无 cutoff）vs PLUMED | 1.3e-1 | 1.4e-17（`diag_antibeta_split.log`） |
| 同上，PLUMED 自身的 ab | — | 紧凑 0.183 → 平移后 0.056：**PLUMED 的值依赖 image**（跨链 strand 对贡献丢失） |
| abo（有 cutoff）两种帧 | ≤ 7.6e-17 | ≤ 8.3e-17 |
| A2 周期性、链有键、CUDA vs eager | rel dF 7.8e-12 | **rel dF 3.4e-3**（`a2_gpu_smoke.log`；对齐前的记录 `a2_gpu_smoke_run2.log`） |

解读：OpenMM（CUDA）把每条链作为一个分子各自 wrap 后交给 TorchForce；跨链 strand 对因此可能被拆开，PLUMED 语义下
不再拼回，值随 OpenMM 的 wrap 选择变化（MD 中分子重新 wrap 时会跳）。对齐前的"总是平移"没有这个问题。

**决定（用户 2026-10-28："还是改回去是对的 但是要写明白原因啊"）：改回"总是平移"。** 原因写在 contract §1.3、
`docs/cv_gyrate_position_secondary.md` G7 与 notes、`backends/torch/secondary.py` 注释。改回后核对：

| 检查 | 结果 |
|---|---|
| A1 + SS CPU（`tests/_out/ss_after_revert.log`） | 28 passed；ab 8.3e-17、abo 6.9e-17、bias 能量 4.9e-13、力 9.3e-13 |
| 拆开帧（`diag_antibeta_split.log`；对齐版留在 `diag_antibeta_split_aligned.log`） | 紧凑帧全部 ≤ 8.3e-17；B 链平移后 ab（无 cutoff）与 PLUMED 差 0.13 —— 有意偏离；abo、abi 仍 ≤ 8.3e-17 |
| A2（`a2_gpu_smoke.log`；对齐版留在 `a2_gpu_smoke_run3_aligned.log`） | 链有键周期体系 CUDA double rel dF 7.8e-12；非周期 7.8e-12；ala2 1.4e-12；无键对照 3.6e-3（体系不真实，见上） |
