# Viper pilot experiment report

## Execution

- Host: `viper`, node `viper07`
- Slurm job: `10925242`
- State: `COMPLETED`, exit code `0:0`
- Runtime: 4 min 12 s
- Peak memory: approximately 0.20 GB
- Allocation: interactive partition, 4 requested CPU cores, 8 GB memory
- Python module: `python-waterboa/2025.06`, Python 3.13.5
- Main dataset: 405 rows at `TTTemp <= 650 °C`, 43 design groups

## Critical qualification

This is a pipeline pilot, not a publication result. The author-verified static
master table is not yet available. Forty-seven conflicting ID/field cells were
temporarily resolved by the strict per-ID mode. The provisional metadata is
stored on Viper at:

```text
/ptmp/jiya/9cr_ml/data/provisional/PROVISIONAL_DO_NOT_PUBLISH.json
```

The raw CSV was not modified.

## Grouped unseen-design results

Values are means over one repeated five-fold grouped split. Errors are in MPa.

| Feature set | Model | Group MAE | Group RMSE | Row R² | Point coverage | Curve coverage | Mean interval width |
|---|---|---:|---:|---:|---:|---:|---:|
| Composition + process | HistGB | 40.76 | 45.82 | 0.889 | 0.952 | 0.889 | 230.69 |
| A3 + Ms | HistGB | 40.91 | 45.85 | 0.890 | 0.951 | 0.839 | 229.15 |
| Phase + derived descriptors | HistGB | 41.48 | 46.15 | 0.893 | 0.976 | 0.908 | 244.94 |
| Predicted PAGS hierarchy | HistGB | 42.08 | 47.06 | 0.884 | 0.964 | 0.908 | 246.69 |
| Oracle PAGS | HistGB | 42.07 | 47.28 | 0.888 | 0.959 | 0.908 | 236.07 |
| Composition + process | GP | 77.40 | 82.96 | 0.624 | 0.953 | 0.906 | 486.18 |
| A3 + Ms | GP | 79.11 | 84.75 | 0.607 | 0.950 | 0.881 | 495.83 |
| Phase + derived descriptors | GP | 93.08 | 99.08 | 0.448 | 0.944 | 0.881 | 533.45 |
| Oracle PAGS | GP | 93.13 | 99.15 | 0.448 | 0.944 | 0.881 | 533.45 |
| Predicted PAGS hierarchy | GP | 95.45 | 101.56 | 0.435 | 0.960 | 0.881 | 551.59 |

## Composition-cluster OOD results

| Feature set | Model | Group MAE | Group RMSE | Row R² | Point coverage | Curve coverage | Mean interval width |
|---|---|---:|---:|---:|---:|---:|---:|
| Predicted PAGS hierarchy | GP | 123.20 | 131.05 | -2.741 | 0.728 | 0.622 | 526.83 |
| Phase + derived descriptors | GP | 125.54 | 133.22 | -2.973 | 0.721 | 0.600 | 522.05 |
| Predicted PAGS hierarchy | HistGB | 145.04 | 152.81 | -1.936 | 0.432 | 0.267 | 267.43 |
| Phase + derived descriptors | HistGB | 145.43 | 153.25 | -1.980 | 0.450 | 0.267 | 265.98 |

## Interpretation

1. The pipeline, grouped validation, PAGS first layer, calibrated intervals and
   OOD protocol execute successfully on the cluster.
2. HistGB is the strongest pilot model for ordinary unseen-design testing.
3. The current GP is substantially worse and produced repeated L-BFGS
   convergence warnings. It should not be the primary model without kernel
   simplification or stronger dimensionality reduction.
4. Current CALPHAD phase-fraction descriptors do not improve grouped prediction
   over composition and processing alone in this pilot.
5. Predicted PAGS and even oracle PAGS do not improve the grouped HistGB result.
   Therefore the hierarchical PAGS branch is not yet empirically justified.
6. All models fail under composition-cluster OOD. The GP becomes more cautious,
   but its nominal 90% intervals remain under-covered. HistGB intervals are
   severely overconfident.
7. Phase-level thermodynamic properties such as G/H/S/U, stability and driving
   force are absent from the current CSV. The richer representation-transfer
   hypothesis cannot be tested from phase fractions alone.

## Decision

Do not launch a larger repeated experiment on the provisionally repaired data.
First obtain the author-verified static master table and, if possible, export
phase-level thermodynamic properties. Then rerun repeated grouped and OOD tests.

