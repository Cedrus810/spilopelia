# MOLINK 腿 A2：组点（COM / CENTER）+ COMBINE（ost_geom_bias 0.6.0）（2026-11-10，181 / 2080 Ti）

方案：`docs/design_molink_leg.md` §3.2 的 A2（= 原 M1b）。用户原话：2026-11-10 "你这边可以开始了 收尾的开始收尾 A2  工作量大 开始"。

**状态：正确性完成（181）。5090 计时没做（用 fulda 要用户点头；**2026-11-14 补做：`experiments/2026-11-14_molink_group_timing/RESULTS.md`**）。`build/molink/` 没换（是 0.5.0），新模块在 `build_v1/`。**

## 语义（和 TorchForce 腿相同，contract §1）

- 组点：distance / angle / torsion / position 的点可以是原子组；默认质心（System 的质量），`center: geometric` = 几何中心；
  CV 用 PBC 且组 > 1 个原子时，组内原子相对第一个原子做最小镜像（x₀ + mic(xᵢ − x₀)）再加权；点与点之间照旧最小镜像。
  去重规则同 CVSet 的 `point_id`（同一组原子、同一权重、同一 whole 标志 = 同一个点）。
- COMBINE：Σ cᵢ·wrap(xᵢ − pᵢ)^nᵢ，参数是周期 CV 时按它的周期包裹到 [−P/2, P/2)；输出非周期；参数可以是任何非 combine 的 CV
  （和 `cv.selection.resolve` 一致，不支持嵌套）；没有 bias 直接用的参数 CV 由组装器自动加进模块。

## 改了什么

| 文件 | 说明 |
|---|---|
| `src/om_sampling/backends/molink/ost_geom_bias.cu` | 0.6.0：`GroupParams`；`groupKernel`（每组一个 block、256 线程、固定树求中心）；`groupForceKernel`（每个组内原子一个 warp，按组顺序取 w̃·F_组，固定 shuffle 树）；`geomBiasKernel` 把组 g 当作点 `kMaxUnique + g`（shared 里 x / f 加 128 个槽），算完把组点上的力写进 scratch；cv_kind 11 = COMBINE（两遍：先所有其它 CV，再 combine 行；dE/ds 在写力之前传回参数）；`parse_groups`、`cv_grp`、`comb_*` 解析与校验；`ensure_groups` 首次 enqueue 时上传一次、地址固定。改前版本 `ost_geom_bias.cu.0.5.0` |
| `src/om_sampling/runtime/molink_force.py` | `_group_index`、`_pad_grp`、`finish_config`、`_combine_entries`；`_cv_entries` 支持组点和 combine（参数排在最后）；`PathBEABFMolink` 的 λ CV 编号改为 `_cv_entries` 之后的实际位置（原来写死 nd + i，combine 参数会挤占）。改前 `molink_force.py.0.5.0` |
| `tests/molink/test_molink_groups.py`（新） | 15 个测试，见下 |
| `tests/molink/test_molink_geom.py` | `test_refusals`：combine、组点现在都支持了，改成拒绝 pathmsd |
| 本目录 | `build.sh`、`run_tests_181.sh`、`ptxas_sm75.log`、日志 |

限制（create 时显式报错）：每个模块最多 128 个组点；组点只用于 distance / angle / torsion / position（xdiff 不行）；COMBINE 行 ≤ 128。组的原子数不限。

ptxas（sm_75）：groupKernel 52 寄存器、栈 0、shared 6 KB；groupForceKernel 58 寄存器、栈 0；geomBiasKernel 栈仍 176 B、shared 26.6 KB、kernel 参数 22.1 KB（< 32 KB）。

## 结果（`tests_groups_181_v1.log`：15 passed，41 s）

| 检查 | 结果 |
|---|---|
| DHFR（周期）：COM 距离、640 原子的 COM 对几何中心（> kMaxUnique = 256）、组 / 原子混合的角（geometric）、4 个 COM 的二面角、COM 的 position x / z、COMBINE（COM 距离²、二面角减 3.0 跨过 ±π 的包裹、角³、一个只被 combine 用到的 coordination）；11 个组点 | MOLINK mixed / double vs TorchForce double：E 3.1e-3（界 1.5e-2），F 8.1e-3（界 9.8e-2）；读数 vs numpy 1.3e-13；5/5 次逐位相同；coordination 被自动加进模块（8 个模块 CV） |
| 组跨晶胞面（自由粒子、不同质量、三斜盒，4 团各 6 个原子，8/8 帧有组被拆到两侧） | E 3.6e-6（界 3.9e-5），F 6.4e-6（界 1.3e-4）；读数 vs numpy 4.2e-15 |
| 路径 B：2D metad 表（COM 距离，COMBINE），PathBMolink vs PathBMetaD | E 9.4e-8（界 1.4e-6），F 7.5e-8（界 1.4e-6） |
| 报错路径（11 条） | 每条按原因字符串核对 |
| SegmentRunner 续跑（两个 COM 距离之和的 umbrella + schedule，周期盒） | 600 步一次跑完 vs 300 + 新 Context 续到 600：位置、速度、colvar 逐位相同 |

界 = 3 × TorchForce（或 PathBMetaD）自己 mixed vs double 的差 + 1e3 eps（同 M1–A1）。

## 回归

整个 `tests/molink` 在 `build_v1`（0.6.0）上：76 passed，1 failed（`tests_molink_all_181_v1.log`，462 s）。失败的是
`test_molink_rmsd.py::test_create_errors` 里拿 `cv_kind 11` 当"不存在的种类"的旧例子（0.6.0 里 11 = COMBINE；交接 11-08 §6 记过的坑）；
改成 12 / "0..11" 后 `test_molink_rmsd.py` 重跑 13 passed（`tests_rmsd_181_v1_rerun.log`）。即 77 个测试全部通过。

## 没做

- 5090 计时（组点 / COMBINE 都是单线程 geomBiasKernel 之外的小 kernel；大组的 groupKernel 每组一个 block）。
- eABF 用组点 / combine 的 CV：只改了 λ 编号的计算（回归里的 `test_molink_eabf.py` 覆盖原有用法），没有新测试。

## 未确认（Claude 推断）

- 每组一个 block（256 线程）对几万原子的组是否够快：没测。
- `split groups` 测试里"组被拆到两侧"的判据是"组内有原子被平移了一个盒矢量、也有原子没动"，8/8 帧满足；没有再按组逐一打印。
