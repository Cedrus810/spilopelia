# OPES_METAD_EXPLORE 第一版：收尾（2026-11-18）

用户原话（2026-11-18，逐字）："OPES_METAD_EXPLORE 做了一半"。设计 `docs/design_opes_explore.md`（OE1–OE5 已定）；
实现与 OE-V1–V3 由另一窗口完成（设计稿 §7，证据在 `tests/_out/opes_explore/`；该窗口在 yayoi 上用 `plumed_all` 做的重放，本文没有重算那份数，只在 181 上重跑了测试）。

## 接手时缺的

1. MOLINK 腿：`TABLE_KINDS` 已含 `opes_explore`，`PathBMolink` 的方法映射没有 → `force_backend: molink` 时 KeyError，没有说明。
2. 文档：contract、STATUS、VALIDATION、项目 CLAUDE.md 都没有登记；路线图还写"待用户定"。
3. 181 上 `plumed4dev` 的正式重放（设计稿 §7.5 列为未做）；GPU 上经 api 的运行。

## 本轮做的

| 项 | 结果 |
|---|---|
| MOLINK 拒绝（`molink_force.py`、`api.py`） | 明确报错（OE4：PathBMetaD / TorchForce 腿），冒烟里核实：报错在建输出目录之前 |
| `tests/opes_explore`（181，`plumed4dev`，含 OE-V1 重放） | **14 passed**（62 s） |
| ala2 CUDA 冒烟（`smoke_ala2_api.py` → `smoke_ala2_api.log`、`smoke_181/ala2/`） | api.Job + strict Sidecar，10,000 步约 940 步/秒，同配置续跑到 12,000 正常；24 个 kernel，高度 1.0，σ = 0.5202 = 0.15·√γ（γ = BARRIER/kT = 12.03）。冒烟通过，没跑长 |
| 文档 | contract §5.1c（与 OPES_METAD 的差异表、行号）、STATUS、VALIDATION、项目 CLAUDE.md（同时登记 VES / OPES_EXPANDED 两份待定初稿）、`docs/method_roadmap.md`、设计稿 §7 第 6 条 |

## 没做

- OE-V4（探索速度 vs 重加权 FES 误差，长任务，跑前报计划）。
- MOLINK 腿支持（OE4 未要求）。
