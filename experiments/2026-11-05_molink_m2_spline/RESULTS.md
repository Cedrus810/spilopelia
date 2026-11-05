# M2 / K2 (a) 的可行性：OpenMM 表格的样条系数在宿主算、模块只求值（2026-11-05，181）

用户 2026-11-05 对 K2（路径 B 的表格插值语义）答："走 a"。即由宿主按 OpenMM `Continuous*DFunction` 的算法算好样条系数，模块只负责求值（`docs/design_molink_leg.md` §5）。

## 做了什么

- OpenMM 的 .cpp 源码本地没有，但环境里装了 `openmm/internal/SplineFitter.h`，`libOpenMM.so` 导出了 14 个 `SplineFitter::` 符号。
- `src/om_sampling/backends/molink/ost_spline_host.cpp`（新，只在宿主跑，`build.sh` 编成 `build/molink/libost_spline_host.so`）：C ABI 包装 `createSpline` / `create2DSpline` / `create3DSpline`，以及 OpenMM 自己的求值函数 `evaluate*Spline`（作参考）。
- `probe.cpp`、`probe2.py`：试出系数的排列，并把 OpenMM CUDA 的表格结果和宿主求值对比。

## 结果（`probe.log`、`probe2.log`）

| 检查 | 结果 |
|---|---|
| 二维排列：格 (i, j) 在 `i + (nx−1) j`，f = Σ c[4a + b] tᵃ sᵇ（t、s 是格内局部坐标） | vs `evaluate2DSpline`：自然边界 3.3e-16，周期边界 4.4e-16；另一种排列（a + 4b）差 0.75 / 1.1 |
| 一维：用 y 和 y'' 的标准三次样条公式 | vs `evaluateSpline`：4.4e-16（自然 / 周期） |
| 三维排列：f = Σ c[a + 4b + 16k] tᵃ sᵇ rᵏ（注意和二维的方向相反） | vs `evaluate3DSpline`：8.9e-16 / 1.1e-15；另一种排列（16a + 4b + k）差 0.53 / 1.13 |
| **OpenMM CUDA 的 CustomCVForce 表格（CV = 粒子的 x、y）vs 同一份系数的宿主求值** | double：1D 7.9e-16，2D 5.0e-16；周期表（参数超出范围、平移包回 [min, max)）1D 6.7e-16，2D 6.7e-16。mixed：1.0e-7 – 1.4e-6（float 舍入） |

**结论**：OpenMM 的 CUDA 表格用的就是 `SplineFitter` 的系数，周期轴是平移包回。MOLINK 模块拿宿主算好的这份系数、按上面的公式求值，就能和现有路径 B（CustomCVForce + 表格）在舍入级一致。K2 (a) 可行。

## 没做

- 三维表的 CUDA 对照（只核对了宿主上的三维排列）。
- 模块本身（M2 的下一步）。
