# PBMetaD 的 MOLINK 腿：原生组合器设计（2026-11-18；PM1–PM4 已定；已实现，PBM-V1–V5 通过，§7）

**状态（2026-11-18）**：PM1–PM4 按建议定（用户"可以"），开工。用户原话：Claude 问"要我写 PBMetaD MOLINK 组合器的设计稿吗？只写设计，不写代码。"，
用户："可以"。背景：同日用户"没 大gpu 可以给你 用 你就简单对拍 一下就行了  之后有时间给你跑超长测试  主要是整体先施工好"；
OPES_EXPLORE / VES / OPES_EXPANDED 的 MOLINK 腿已接（`experiments/2026-11-18_molink_new_tables/RESULTS.md`），四个新方法里只剩
PBMetaD 在 MOLINK 上被拒绝（`docs/design_pbmetad.md` §8 第 5 条）。

**依据（已读）**：`docs/design_pbmetad.md`（§1 PLUMED 公式、§2.1 组合器、§3.6 下溢、§8 勘误）；contract §5.1b；
`runtime/openmm_torchforce.py` `PathBPBMetaD`；`runtime/molink_force.py` `PathBMolink`；
`backends/molink/ost_geom_bias.cu`（0.8.6：头注释 0.2.0 表格段、`geomBiasKernel` 的表块 :1926–1983、create 时的表键解析
:3179–3346、`tables` 缓冲区检查 :3483–3510、`kMaxCV = 64` :241）；molink `docs/ABI_MODULE_LOADER_DESIGN.md` §2.3、§2.9
（一个模块可以有多张表，全部首尾相接放在一个 `tables` 缓冲区里，create JSON 的 `"tables"` 给出各自的 offset）；
`docs/design_molink_leg.md` §2–§3（验证模板、K2 (a)、版本号规则）。

## 1. 要算什么（与 TorchForce 腿相同，不新增语义）

N 个 family，第 i 个是 CV s_i 上的一张一维表 t_i（节点值 = Sidecar 给的 family 表，OpenMM `Continuous1DFunction` 的样条，
周期 family 回卷到 [−π, π]，非周期 family 夹到 [lo_i, hi_i] = 网格两端各往里 8 ulp，夹取区外该 family 的表力为 0）：

```
V_i = t_i(arg_i)                         dV_i/ds_i = t_i'(arg_i) · [arg_i 没被夹住]
B   = min(V_0, V_1, …)                   （按 family 顺序逐个取 min）
E   = Σ_i exp((B − V_i)/kT)              （按 family 顺序求和）
V   = B − kT·log(E/N)
dV/ds_i = (exp((B − V_i)/kT) / E) · dV_i/ds_i      = PLUMED PBMetaD.cpp:1239–1242 的 softmax 形式
```

这正是 `PathBPBMetaD` 的 Lepton 表达式（`design_pbmetad.md` §2.1，B 移位是精确的，不是近似）。差别只在求导方式：Lepton 对
表达式做符号求导（经过 min 的分支），模块直接写 softmax 形式；两者解析相等，数值差在舍入级，由 PBM-V1 的噪声界覆盖。

## 2. 模块怎么改（`ost_geom_bias` 0.8.6 → 0.8.7，按用户 11-13 的版本号规则升第三位）

| 部分 | 做法 |
|---|---|
| create 键（新增、全部可选，0.8.6 的配置不变） | `pb_cv`（N 个 CV 下标）、`pb_n`（每 family 节点数，≥ 3）、`pb_min` / `pb_max`、`pb_periodic`（**每 family 一个**，不同于 `table_periodic` 的一个旗）、`pb_lo` / `pb_hi`（非周期 family 的夹取界）、`pb_kbt`（一个数，kJ/mol）。与 `table_*` 互斥：同一模块里两者都给就 create 失败（报错写明） |
| 表布局 | runtime 只有一张表 `"bias"`，长度 Σ 2·n_i：family i 在 offset 2·Σ_{j<i} n_j，内容 `[y_0..y_{n−1}, y''_0..y''_{n−1}]`，就是现有 1D 表的布局逐 family 拼接。系数由宿主的 `ost_spline1d` 按各自的 periodic 旗算（K2 (a) 不变） |
| 求值 | `geomBiasKernel` 里现有表块之后、COMBINE 链式之前加一块：逐 family 用现有 1D 样条代码求 V_i、dV_i/ds_i；然后 B、E、V、softmax 按 §1 的顺序算，`e += V`，`dEds[pb_cv[i]] += w_i · dV_i/ds_i · dtds_i`。之后的 COMBINE / pair / RMSD / hydration 等的力回填都走现有的 dEds 路径，所以任何模块 CV 都能当 family |
| 并行与确定性 | 和现有表一样在单线程的 `geomBiasKernel` 里做，顺序固定，没有原子操作，结果逐位可复现；N ≤ 64 个一维样条，量级和现有 3D 表块相当 |
| 上限 | family 是模块的 CV，所以 N ≤ `kMaxCV` = 64；超过时在 create 就报错（写明上限）。TorchForce 腿没有上限（PB5），这是 MOLINK 腿的声明限制（PM2） |
| create 报错（逐条核对文字） | `pb_*` 各列表长度不一致；`pb_n` < 3；`pb_max` ≤ `pb_min`；非周期 family 不满足 min ≤ lo < hi ≤ max；`pb_kbt` ≤ 0；`pb_cv` 越界或重复；与 `table_*` 同时出现；`tables` 缓冲区长度 ≠ Σ 2·n_i |

不改 `abi.h`，不改 molink runtime（多张表 / 一张表都在 §2.9 约定之内）。

## 3. Python 侧

| 文件 | 改动 |
|---|---|
| `runtime/openmm_torchforce.py` | `PathBPBMetaD` 里与后端无关的部分抽成 `_init_pb_spec`（spec 检查、family 网格、sizes / offsets、kbt、`check_inside`），构造函数改用它，算术不变（照今天 `PathBMetaD._init_table_spec` 的做法） |
| `runtime/molink_force.py` | 新类 `PathBPBMolink(PathBPBMetaD)`：调用 `_init_pb_spec`，按 §2 写 `pb_*` 配置，建 MOLINKForce，一张表 `"bias"`；`set_values` = 只对变了的 family 重算 1D 系数（缓存上一份），拼接后一次 `setTableValues` + `updateParametersInContext`；`backend = "molink"`；`cv_values` 不支持（走 §5.5 读数，同 PathBMolink）。`PathBMolink` 对 pbmetad 的报错改成指向 `PathBPBMolink` |
| `runtime/api.py` | `force_backend: molink` + pbmetad 不再拒绝，改建 `PathBPBMolink` |
| Sidecar、协议、checkpoint | 不动：`prepare` 本来就给拼接的 family 节点值，和 TorchForce 腿相同 |

## 4. 验证计划（按 `design_molink_leg.md` §3 的模板；只在 181 上做，用户："简单对拍 一下就行了"）

| 编号 | 内容 |
|---|---|
| PBM-V1 | 组合器对拍：同一组 family 表（随机光滑节点值），MOLINK mixed / double vs PathBPBMetaD double，CUDA，200 个随机构型（含非周期 family 的夹取区外）。用例：N=2 周期双扭转、N=2 非周期、N=4 混合周期（同 PB-V1 的覆盖面）。界 = 3 ×（PathBPBMetaD mixed vs double）+ 1e3·eps64·max\|参考\|（同 M2a 与今天新表的推法） |
| PBM-V2 | 数值探针：① 各 family 的 V_i 相等（min 有并列分支）时能量和力与 PathBPBMetaD 一致；② 全部 V_i ≈ 800 kT 的表仍有限（PB-V2 同款；不移位的写法会得 inf，作为反向对照在 numpy 里算） |
| PBM-V3 | runner：DoubleWell2D 上 x、y 两个 family（非周期），strict Sidecar PBMetaD 跑在 MOLINK 腿，MD 崩溃续跑逐位；终表再装进两条腿对拍（同今天 `test_molink_new_tables.py` 的结构） |
| PBM-V4 | create 报错路径：§2 表里每一条都核对报错文字，不只看返回码 |
| PBM-V5 | ala2 经 api.Job（`force_backend: molink`）φ/ψ PBMetaD 冒烟，含续跑；输入与 `experiments/2026-11-18_pbmetad` 的 TorchForce 腿冒烟相同 |
| 回归 | 新模块在实验目录里时：`tests/molink` 整套（用 `OM_ES_MOLINK_MODULES` 指过去）；换进 `build/molink/` 之后再跑默认路径（PM3） |

不做：5090 / 4090 计时（等用户给卡）、PB-V4 类的 FES 长任务、多 walker。

## 5. 做不到或会不一样的地方

1. N ≤ 64（模块 CV 上限；TorchForce 腿无上限）。
2. 坐标进模块是 float32（ABI），double Context 上也只有 float32 级——与所有 MOLINK 模块相同。
3. softmax 直接求 vs Lepton 符号求导：解析相等，舍入级差别。
4. E 下溢（全部 V_i/kT > ~745）与 TorchForce 腿相同，记录不防御（`design_pbmetad.md` §3.6）。
5. PF / INTERVAL / 多 walker 照 PB1–PB4，两条腿都不做。

## 6. 用户决定（2026-11-18：Claude 问"PM1–PM4 都按建议定吗？"，用户："可以"——全部按建议）

| # | 问题 | 建议 |
|---|---|---|
| PM1 | family 表放一张 runtime 表还是 N 张 | **一张表 `"bias"`，family 逐个拼接**：runtime 每次 `updateParametersInContext` 本来就上传全部表，分 N 张没有省下传输；一张表时模块的 `tables` 长度检查与现有一致，宿主只调一次 `setTableValues` |
| PM2 | MOLINK 腿 N 的上限 | 用模块现有的 `kMaxCV = 64`，超过在 create 时按名字报错；不为它改模块的 CV 上限 |
| PM3 | 构建落盘 | 新模块先编到 `experiments/2026-11-18_pbmetad_molink/build_v10/`，用 `OM_ES_MOLINK_MODULES` 测；`build/molink/` 等你说"换"再换（照 0.8.x 以来的做法，旧版备份到实验目录） |
| PM4 | 验证范围 | §4 的 PBM-V1–V5 + 回归，只在 181；5090 计时和长任务以后有卡再说 |

## 未确认（Claude 推断）

- 在单线程 `geomBiasKernel` 里加 N 个一维样条，对每步开销的影响推断很小（现有 3D 表块每步要算 64 个系数项，N=4 的 PB 只有 4 次一维求值 + N 次 exp），没有测。

## 7. 实现记录（2026-11-18，Claude）

- 按 §2–§3 实现，没有偏离：模块 0.8.7（`pb_*` 键、单线程组合器、一张拼接表、N ≤ 64、create 报错）；`PathBPBMetaD._init_pb_spec` /
  `_clamp_limits` 抽出；`PathBPBMolink`；`api.Job` 不再拒绝。另加：`GeomParams` 的 `static_assert`（kernel 参数 ≤ 32764 字节）、
  `build.sh` 的可选输出目录 `OM_ES_MOLINK_BUILD_OUT`。
- 构建在 `experiments/2026-11-18_pbmetad_molink/build_v10/`（PM3）；16:25 用户"可以"后换进 `build/molink/`，默认路径 `tests/molink` 171 passed。
- PBM-V1–V5 通过、`tests/molink` + `tests/pbmetad` 回归 182 passed（181）；数值见 `experiments/2026-11-18_pbmetad_molink/RESULTS.md`。
- 未做：5090 计时；长任务；多 walker。
