# MOLINK 腿 M1：通用几何 CV + 静态 bias 模块（2026-11-05，181）

设计：`docs/design_molink_leg.md`（用户 2026-11-05："你可以转起来。。。。明确 MOLINK 做起来 多个方法 都做起来"）。
设计稿 `OpenMM_ES_Plan_v0.3.md` 同日修订：§0.1.1 加记录，§7 加 MOLINK 腿，§13 "不为最简单的几何 CV 自研 CUDA 插件"作废（备份
`experiments/2026-11-04_molink_vs_torch_5090/OpenMM_ES_Plan_v0.3.md.before_2026-11-05`）。

## 做了什么

| 文件 | 内容 |
|---|---|
| `src/om_sampling/backends/molink/ost_geom_bias.cu`（新） | C ABI 模块 0.1.0：CV = distance / angle / torsion / position x·y·z（点 = 单个原子；`cv_pbc` 时每个差向量用 `box` 取最小镜像，和 `backends/torch/geometry.mic` 同序同式）；bias 项 = harmonic / upper_wall / lower_wall（kappa、at 取自全局参数，exp / eps / offset 是常数，周期 CV 的差按 remainder 包回）。单线程、double，每个原子的力先在 double 里累加、最后写一次 float；先清零全部 3N。create JSON 按 molink 装载器 §2.4；导出 `molink_module_create_error`（§2.5） |
| `src/om_sampling/backends/molink/build.sh`（新） | 编到 `<项目>/build/molink/libost_geom_bias.so`（sm_75/86/89/120 + PTX），不装进环境 |
| `src/om_sampling/runtime/molink_force.py`（新） | `PathAMolink(PathABias)`：读数图、全局参数名和顺序、静态 bias 都继承自 `PathABias`（`add_to_system=False`），力换成 `MOLINKForce("abi.module")`；只把静态 bias 用到的 CV 放进模块；不支持的种类 / 原子组按名字报错，不退回 TorchForce。molink 构建由 `OM_ES_MOLINK_BUILD` 给出 |
| `runtime/api.py` | `run.force_backend: torch | molink`（K1，按建议；默认 torch）；molink 时用 `PathAMolink`；molink 配路径 B 的 bias（metad / opes_metad / eabf）报错（M2 才做）；`run.json` 记后端 |
| `runtime/openmm_torchforce.py` `_platform_identity` | 后端不是 torch 时，在 identity 的 platform 一节加 `force_backend`；TorchForce 运行的 identity.json 不变；从 molink 换到 torch 续跑像换平台一样默认拒绝 |
| `tests/molink/test_molink_geom.py`（新，gpu，需要 `OM_ES_MOLINK_BUILD`） | 见下 |

## 结果（181，2080 Ti；molink 构建 `ldr-20261104T163859`；`tests/_out/molink_m1_2026-11-05.log`、`molink_m1_api_2026-11-05.log`）

测试时 181 的 GPU 被别人的进程占着（100 %，708 MiB），只影响速度，不影响下面的正确性数字。

| 检查 | 结果 |
|---|---|
| 对拍，周期三斜盒子（200 个随机构型，坐标在盒子外也有；7 个 CV、10 个 bias 项，d01 同时在 harmonic 和 lower_wall 里） | MOLINK（mixed / double Context）vs TorchForce double：能量 6.4e-4、力 4.6e-3 kJ/mol/nm；TorchForce 自己 mixed vs double：能量 2.6e-3、力 1.2e-2（界取后者 3 倍加 double 舍入底）；TorchForce double vs numpy 参考 2.0e-12 |
| 对拍，非周期 | MOLINK vs TorchForce double：能量 2.6e-4、力 2.2e-2；TorchForce mixed vs double：1.2e-3、1.4e-2 |
| setParameter（改 at 和 kappa） | 下一次力评估生效：MOLINK 266.669 → 129.521，TorchForce double 129.521（差 7e-6） |
| 拒绝 | gyrate（"kind 'gyrate' has no MOLINK module"）、原子组（"single atoms"） |
| runner（SegmentRunner，umbrella 带 schedule，运行中每段 setParameter；600 步一次跑完 vs 300 步 + 新 Context 续跑） | 末态位置、速度、colvar.dat 逐位相同 |
| api（`force_backend: molink`） | 跑通；identity.json 的 platform 里有 `force_backend: molink`，run.json 记了；同一输出改成 torch 续跑 → 按名字拒绝；molink + metad → "static biases only" 拒绝 |
| 回归 | `tests/api` + `tests/restart`：23 passed（`tests/_out/api_restart_2026-11-05_molink.log`） |

## 没做

- 同卡计时（通用模块 vs φ/ψ 专用模块 vs TorchForce）：181 的 GPU 当时被占；要在空闲的 5090 / 4090 上测。
- M1b（原子组、COMBINE）、M2（路径 B）、M3（重 CV）。
- 原子组 / 质心点的 CV、PLUMED 对照（M1 的语义已经和 TorchForce 腿对上，TorchForce 腿以前和 `plumed driver` 对过）。
