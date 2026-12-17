# Viper 原论文协议实验结果

## 实验协议

- Slurm job: `10925325`，状态 `COMPLETED`，退出码 `0:0`，耗时 `00:39:35`
- 数据：按原论文仅保留测试温度 `TTTemp <= 650 °C`，共 405 行
- 主评估：普通逐行 5-fold，重复 10 次，共 50 个外层测试折
- 内层调参：普通逐行 3-fold；训练折中另留 20% 用于区间校准
- 模型：Random Forest、HistGradientBoosting、Gaussian Process
- 特征：composition/process、thermo、phase delta、实测 PAGS、预测 PAGS

## 主要结果

以下均为 50 个外层测试折的均值 ± 标准差。

| 特征表示 | 模型 | MAE (MPa) | RMSE (MPa) | R² | 90% 点覆盖率 |
|---|---|---:|---:|---:|---:|
| thermo | HistGB | **13.41 ± 1.67** | **17.72 ± 2.36** | **0.9889 ± 0.0034** | 0.925 |
| composition + process | HistGB | 13.44 ± 1.70 | 17.91 ± 2.51 | 0.9886 ± 0.0039 | 0.926 |
| phase delta | HistGB | 13.52 ± 1.75 | 18.05 ± 2.59 | 0.9884 ± 0.0039 | 0.926 |
| oracle PAGS | HistGB | 13.59 ± 1.80 | 18.08 ± 2.59 | 0.9884 ± 0.0039 | 0.929 |
| predicted PAGS | HistGB | 14.92 ± 2.16 | 20.08 ± 3.58 | 0.9856 ± 0.0056 | 0.929 |
| composition + process | GP | 16.74 ± 2.27 | 24.11 ± 4.13 | 0.9796 ± 0.0062 | 0.934 |
| thermo | Random Forest | 19.11 ± 2.27 | 24.76 ± 3.04 | 0.9783 ± 0.0063 | 0.929 |

## 与原论文对比

原论文报告 Random Forest 的 MAE 为 16.4 MPa、R² 为 0.983。当前最佳 HistGB 在相同类型的普通 5-fold 主协议下达到 MAE 13.41 MPa、R² 0.9889：MAE 下降约 18.2%，R² 增加约 0.0059。

该比较不是严格逐代码复现：当前实验采用重复 5-fold、内层调参和独立区间校准，而论文的具体随机折分索引不可得。因此应表述为“同类验证协议下的性能对照”，不应表述为严格复现后的显著性胜出。

## 结论与限制

1. 当前主模型应选 `thermo + HistGB`；90% 预测区间的实际点覆盖率为 92.5%，平均区间宽度为 66.48 MPa。
2. `thermo` 相对 `composition + process` 的增益很小（MAE 仅改善 0.03 MPa），不能据此宣称 CALPHAD 表示带来明显精度提升。
3. phase-delta 和 PAGS 消融未继续改善主指标；预测 PAGS 的误差传播尤其明显。PAGS 第一层暂不应进入最终主模型。
4. GP 出现多次 L-BFGS 收敛警告，并且精度低于 HistGB；可保留为概率建模基线，不宜作为当前主模型。
5. 当前数据仍使用 `PROVISIONAL_DO_NOT_PUBLISH` 的冲突字段众数修复。47 个静态字段冲突未由原始数据来源确认前，这些数值只能作为开发实验结果，不能作为论文最终结果。
6. 普通逐行 5-fold 会让同一合金在不同温度下同时出现在训练集和测试集，这是按原论文执行的主协议。Group/OOD 结果应作为补充泛化证据单独报告。

## 结果文件

- `outputs/viper_original_protocol/benchmark_summary.csv`
- `outputs/viper_original_protocol/fold_metrics.csv`
- `outputs/viper_original_protocol/predictions.csv`
- `outputs/viper_original_protocol/original-10925325.out`
- `outputs/viper_original_protocol/original-10925325.err`
