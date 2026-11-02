# 2026-11-02 · 第二条力后端（MOLINKForce）的对拍基准：TorchForce 腿，DHFR 路径 A φ/ψ

来源：molink-ab 窗口转来的需求第 4 项（"准备对拍基准"）；用户（本窗口）："对的  我们慢慢新增。。。（因为 torch 现在都是热的"。
纯新增：只加了本目录，没有改 `src/`。

## 用例（与 10-28 性能账本 `ledger_protein.py` 的 torchA_pp 相同）

DHFR（openmmtools `dhfr/JAC.prmtop` + `JAC.inpcrd`，PME 0.9 nm，HBonds，23,558 原子），中间那个蛋白残基（residue 79）的 φ/ψ，
harmonic：P0 = κ [200, 150] kJ/mol/rad²、中心 [−1.2, 2.9] rad；另一组全局参数 P1 = κ [300, 100]、中心 [0.5, −0.5]（检验 setParameter 通路）。
全局参数名 `us_kappa_phi, us_kappa_psi, us_at_phi, us_at_psi`。CV 原子见 `baseline_summary.json` 的 `cv_atoms`。

帧：最小化 200 步后，用路径 A（CUDA mixed，LangevinMiddle 300 K / 1 ps⁻¹ / 2 fs，种子 20261102）每 1000 步取一帧，共 20 帧；
坐标是 getState 原样输出（连续，不包回盒子；与 MOLINKForce/Tool S 拿到的坐标同一语义），每帧带盒子。

## 文件 `baseline_dhfr_pp.npz`（10.8 MB）

| 键 | 形状 | 内容 |
|---|---|---|
| `positions_nm`, `box_nm`, `steps` | (20, 23558, 3), (20, 3, 3), (20,) | 帧 |
| `cv_names`, `cv_atoms` | (2,), (8,) | CV 名；CV 用到的原子 |
| `cv_numpy`, `cv_readout` | (20, 2) | numpy float64 参考；float64 读数（CVSet，contract §5.5） |
| `param_names`, `param_values` | (4,), (2, 4) | 全局参数名；P0、P1 的值 |
| `energy_numpy` | (2, 20) | 按参数组、按帧的 bias 能量，numpy float64 参考（kJ/mol） |
| `energy_mixed`, `energy_double` | (2, 20) | TorchForce，CUDA mixed / double，只取 bias 的 force group |
| `forces_mixed`, `forces_double` | (2, 20, 23558, 3) | 同上，力（kJ/mol/nm） |

## 噪声尺度（181，2080 Ti，openmm 8.5.2，torch 2.12.0；`baseline_summary.json`）

| 量 | 最大差 | 量级 |
|---|---|---|
| float64 读数 vs numpy（CV） | 4.4e-16 rad | |
| TorchForce double vs numpy（能量） | 2.3e-13 kJ/mol | 能量 0.95–871 kJ/mol |
| TorchForce mixed vs double（能量） | 2.3e-3 kJ/mol | 相对约 2.6e-6 |
| TorchForce mixed vs double（力） | 0.045 kJ/mol/nm | 最大 |F| 8437，相对约 5e-6 |
| CV 原子以外的力 | 全部严格为 0 | |

用法：另一条腿在同样的帧和参数组上算出能量和力，与 `energy_double` / `forces_double` 比较。mixed 精度下的差别应与上表"mixed vs double"同一量级；
容差取这个噪声的几倍、为什么取这个倍数，由做对拍的一方写明（plan §11）。这里不给通过 / 不通过的阈值。
