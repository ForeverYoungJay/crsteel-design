# CrSteel Design

面向 9–12% Cr 钢的屈服强度预测与合金逆向筛选工作流。

## 方法

```mermaid
flowchart TD
    A[原始合金 CSV] --> B[数据审计与静态字段核对]
    B --> C[冻结建模表与合金设计分组]
    C --> D[构建成分、工艺、温度和热力学特征]
    D --> E[外层留出评估与内层调参]
    E --> F[屈服强度预测、90% 区间校准与适用域检查]
    F --> G[误差与区间覆盖率评估]
    F --> J[候选适用域与约束筛选]
    H[Sobol 采样候选成分与工艺] --> I[外部 CALPHAD 计算候选特征]
    I --> J
    J --> K[按强度下界或目标强度排序]
```

基线使用成分、热处理工艺和测试温度。特征消融依次考察相变温度 A3 与 Ms、热处理相分数及其变化，以及实测或交叉拟合预测的原奥氏体晶粒尺寸（PAGS）。每个外层训练集内完成调参与区间校准，留出折用于评估。逆向筛选读取外部 CALPHAD 的候选特征，并结合预测区间、成分适用域和物理约束排序。

## 实验结果

> **开发阶段结果。** 实验使用 405 条测试温度 ≤ 650 °C 的记录，覆盖 43 个独立设计组。47 个静态字段冲突暂用同一合金 ID 内的严格众数填补，仍待作者回源核对。这些结果仅用于开发评估。

| 验证协议 | 外层测试折 | 最低 MAE 对应配置 | MAE（MPa） | 逐行 R² | 90% 区间实测点覆盖率 |
| --- | ---: | --- | ---: | ---: | ---: |
| 逐行 5 折 × 10 次 | 50 | HistGB + 热力学 | 13.41 ± 1.67 | 0.989 | 92.5% |
| 未见设计组 5 折 | 5 | HistGB + 成分与工艺 | 40.76 ± 15.03 | 0.889 | 95.2% |
| 逐一留出 5 个成分簇（OOD） | 5 | 高斯过程 + 预测 PAGS | 123.20 ± 113.43 | −2.741 | 72.8% |

表中 MAE 为各测试折的均值 ± 标准差。逐行协议对记录计算 MAE，允许同一合金的不同温度记录出现在训练与测试折中。后两种协议先在折内计算各设计组的 MAE，再对设计组取等权平均。成分簇留出实验只测试了相分数衍生特征与预测 PAGS 两组特征。

### 逐行验证与特征消融

![逐行验证中三种模型和五组特征的 MAE，误差线为 50 个外层测试折的标准差](docs/results/row-wise-mae.png)

HistGB 在五组特征下均取得最低逐行 MAE。加入 A3、Ms 后，HistGB 的 MAE 从 13.44 降至 13.41 MPa。加入相分数衍生特征或 PAGS 后，MAE 未进一步降低。

### 未见合金与成分外推

![在两种留出协议都测试过的四组配置中，成分簇留出的 MAE 更高、预测区间覆盖率更低](docs/results/design-generalization.png)

图中四组配置在两种协议下均有测试。逐一留出成分簇后，各配置的设计组平均 MAE 为 123.20–145.43 MPa，标称 90% 的预测区间实际点覆盖率为 43.2%–72.8%。成分外推的误差和覆盖率是当前模型的主要限制。

图表直接读取 Viper 实验汇总，可用 `python scripts/plot_benchmark_results.py` 重新绘制。完整指标见[逐行验证 CSV](docs/results/row-wise.csv)、[设计组留出 CSV](docs/results/grouped.csv)和[成分簇留出 CSV](docs/results/composition-ood.csv)。实验设置与说明见[逐行验证报告](EXPERIMENT_VIPER_ORIGINAL_PROTOCOL.md)和[分组及成分簇留出报告](EXPERIMENT_VIPER_PILOT.md)。

## 1. 安装

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

所有命令也可写成 `.venv/bin/python -m crsteel ...`。

## 2. 数据审计

```bash
.venv/bin/crsteel --config configs/default.yaml audit --output outputs/audit
```

主要输出：

- `audit_report.json`：数据规模、温度覆盖、成分/相分数和质量检查；
- `static_conflicts.csv`：同一 ID 内本应静态却随测试温度变化的字段。
- `static_override_template.csv`：无冲突字段已填入，冲突单元格留空等待回源核对；代码不会自动选择其中某个值。

审计不会修改原始 CSV。

## 3. 数据冻结

当前数据存在静态字段冲突，因此直接冻结会以退出码 2 停止：

```bash
.venv/bin/crsteel --config configs/default.yaml freeze --output data/processed
```

请从原始 CALPHAD 结果建立经作者核对、每个 ID 一行且包含全部静态字段的修正表，然后执行：

```bash
.venv/bin/crsteel --config configs/default.yaml freeze \
  --static-override path/to/verified_static_master.csv \
  --output data/processed
```

输出：

- `alloy_static_master.csv`；
- `ys_long.csv`；
- `modeling_table.csv`；
- `data_dictionary.csv`；
- `freeze_metadata.json`。

`design_group`由成分与工艺签名生成。在`grouped`和`composition_ood`模式下，相同设计不会跨训练/测试折；`original_5fold`模式则有意按记录随机划分。

## 4. 原论文普通5-fold与补充稳健性验证

默认主协议遵循原论文：对记录进行普通5-fold划分并重复10次，用于与原论文结果直接比较：

```bash
.venv/bin/crsteel --config configs/default.yaml benchmark \
  --table data/processed/modeling_table.csv \
  --feature-sets composition_process,thermo,phase_delta \
  --models elasticnet,svr,random_forest,hist_gb,gpr \
  --split-mode original_5fold \
  --output outputs/benchmark
```

输出同时包含原论文可比的逐行 (R^2)/MAE/RMSE，以及按独立设计宏平均的误差。普通5-fold允许同一合金的不同温度记录分布在训练和测试折中，这是有意复现原论文协议。

未见合金Group CV作为补充分析显式运行：

```bash
.venv/bin/crsteel --config configs/default.yaml benchmark \
  --table data/processed/modeling_table.csv \
  --feature-sets phase_delta,predicted_pags \
  --models hist_gb,gpr \
  --split-mode grouped \
  --output outputs/benchmark_grouped
```

成分聚类留簇OOD测试同样作为补充：

```bash
.venv/bin/crsteel --config configs/default.yaml benchmark \
  --table data/processed/modeling_table.csv \
  --feature-sets phase_delta \
  --models hist_gb,gpr \
  --split-mode composition_ood \
  --output outputs/benchmark_ood
```

可用特征集：

- `composition_process`：成分、工艺、测试温度；
- `thermo`：增加 A3、Ms；
- `phase`：再增加 T1/T2 相分数；
- `phase_delta`：再增加逐相 T2−T1、T2+T1、基体/析出相总量、活跃相数、相分数熵和集中度；
- `predicted_pags`：混合第一层，使用组级交叉拟合的 PAGS 预测值及其不确定度，并结合全部 CALPHAD 派生描述符；
- `oracle_pags`：仅用于实测 PAGS 上界，不可作为默认部署模型。

建议用以下消融直接检验两层框架：

```bash
.venv/bin/crsteel benchmark \
  --table data/processed/modeling_table.csv \
  --feature-sets composition_process,thermo,phase_delta,predicted_pags,oracle_pags \
  --models hist_gb,gpr \
  --output outputs/hierarchical_ablation
```

`predicted_pags`在每个外层训练折内部进行PAGS交叉拟合。测试合金不会使用实测PAGS；第二层同时接收`PAGS_HAT`与`PAGS_HAT_STD`。

### Phase-level热力学属性命名

若Thermo-Calc继续导出各相的Gibbs能、焓、熵、内能等属性，采用以下列名即可自动生成析出相分数加权均值、加权方差及两热处理状态的和值/差值：

```text
T1_PROP_G__M23C6
T1_PROP_G__VN
T2_PROP_G__M23C6
T2_PROP_G__VN
T1_SYS_U
T2_SYS_U
```

一般格式为`T1_PROP_<property>__<phase>`、`T2_PROP_<property>__<phase>`；系统属性使用`T1_SYS_<property>`和`T2_SYS_<property>`。当前CSV没有这些phase-level属性，代码不会用相分数或插值伪造它们。

## 5. 保存最终概率模型

根据 benchmark 结果显式选择模型，不要只因配置默认值而选择 GP：

```bash
.venv/bin/crsteel --config configs/default.yaml fit \
  --table data/processed/modeling_table.csv \
  --model gpr \
  --feature-set phase_delta \
  --output outputs/final_model.joblib
```

若消融证明预测PAGS有效，则将`--feature-set`改为`predicted_pags`。模型bundle会同时保存PAGS surrogate，候选筛选时自动先预测PAGS及其不确定度。

bundle 同时保存特征定义、模型、曲线级 conformal 校准器和 composition OOD 检测器。

700–800 °C 高温压力测试在最终模型冻结后单独运行：

```bash
.venv/bin/crsteel high-temperature \
  --table data/processed/modeling_table.csv \
  --bundle outputs/final_model.joblib \
  --output outputs/high_temperature
```

样本数少于 3 的温度（当前 800 °C）只输出个案预测，不汇总总体性能。

## 6. 候选生成、CALPHAD 与筛选

先根据实际冶金边界修改 `configs/design_space.example.yaml`，尤其不要把示例范围直接解释为已验证的安全设计空间。

```bash
.venv/bin/crsteel generate \
  --design-space configs/design_space.example.yaml \
  --output outputs/candidates_raw.csv
```

代码不伪造 CALPHAD 结果。外部适配器必须读取候选并输出包含 A3、Ms、T1/T2 相分数的 CSV：

```bash
.venv/bin/crsteel calphad \
  --input outputs/candidates_raw.csv \
  --output outputs/candidates_calphad.csv \
  --command 'python path/to/thermocalc_adapter.py --input {input} --output {output}'
```

高温强度稳健下界筛选：

```bash
.venv/bin/crsteel --config configs/default.yaml screen \
  --bundle outputs/final_model.joblib \
  --candidates outputs/candidates_calphad.csv \
  --temperature 600 \
  --objective lcb \
  --output outputs/candidates_ranked.csv
```

指定目标强度筛选：

```bash
.venv/bin/crsteel --config configs/default.yaml screen \
  --bundle outputs/final_model.joblib \
  --candidates outputs/candidates_calphad.csv \
  --temperature 600 \
  --objective target \
  --target-ys 350
```

输出保留预测上下界、OOD比例、适用域标签、物理过滤结果和排序依据。没有“实验—更新模型—再次选点”的闭环时，应称为 uncertainty-aware inverse screening，而不是已经完成 Bayesian optimization。

## 7. 测试

```bash
.venv/bin/pytest
```

## 8. 复现原则

- 原始数据只读，所有修正通过单独的作者核对表输入；
- 全部缩放、特征过滤、调参和校准只在训练折完成；
- 主复现实验按记录进行普通5-fold；Group/OOD补充实验的重采样单位为`design_group`；
- 700–800 °C 不用于主模型选择；
- PAGS 默认不进入可部署模型；
- CALPHAD 由外部可审计适配器真实计算，代码不会用插值冒充 CALPHAD。
