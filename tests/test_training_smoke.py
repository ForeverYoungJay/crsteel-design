from __future__ import annotations

import pandas as pd

from crsteel.training import benchmark, fit_final_model


def synthetic_table() -> pd.DataFrame:
    rows = []
    for index in range(10):
        carbon = 0.08 + 0.01 * index
        chromium = 8.5 + 0.25 * index
        for temperature in [25.0, 300.0, 500.0, 600.0]:
            rows.append(
                {
                    "ID": index,
                    "design_group": f"G{index:03d}",
                    "TTTemp": temperature,
                    "YS": 650 + 500 * carbon + 8 * chromium - 0.55 * temperature,
                    "Normal": 1000 + 5 * index,
                    "Temper1": 750 + 2 * index,
                    "Temper2": 0,
                    "PAGS": 10 + 0.1 * index,
                    "A3_Temperature_C": 850 - 2 * index,
                    "Ms_C": 320 - 3 * index,
                    "T1_VPV_FCC": 0.99 - 0.001 * index,
                    "T2_VPV_FCC": 0.01 + 0.001 * index,
                    "T2_VPV_BCC_FE": 0.97 - 0.001 * index,
                    "wFe": 100 - carbon - chromium,
                    "wC": carbon,
                    "wCr": chromium,
                }
            )
    return pd.DataFrame(rows)


def config() -> dict:
    return {
        "data": {
            "id_column": "ID",
            "temperature_column": "TTTemp",
            "target_column": "YS",
            "main_max_temperature_c": 650,
            "composition_prefix": "w",
            "process_columns": ["Normal", "Temper1", "Temper2"],
            "phase_prefixes": ["T1_VPV_", "T2_VPV_"],
            "physics_columns": ["A3_Temperature_C", "Ms_C"],
        },
        "features": {"set": "thermo", "include_fe": False, "variance_threshold": 1e-12},
        "validation": {
            "outer_splits": 2,
            "outer_repeats": 1,
            "inner_splits": 2,
            "calibration_fraction": 0.2,
            "interval_alpha": 0.1,
            "random_seed": 3,
        },
        "training": {
            "models": ["elasticnet"],
            "primary_model": "elasticnet",
            "pags_n_estimators": 10,
            "pags_min_samples_leaf": 1,
            "n_jobs": 1,
        },
        "ood": {"threshold_quantile": 0.95, "pca_variance": 0.95},
    }


def test_benchmark_and_fit_smoke(tmp_path):
    table = tmp_path / "table.csv"
    synthetic_table().to_csv(table, index=False)
    metadata = benchmark(table, tmp_path / "benchmark", config())
    assert metadata["design_groups"] == 10
    summary = pd.read_csv(tmp_path / "benchmark" / "benchmark_summary.csv")
    assert summary.loc[0, "model"] == "elasticnet"
    bundle = fit_final_model(table, tmp_path / "model.joblib", config())
    assert bundle.model_name == "elasticnet"
    assert (tmp_path / "model.joblib").exists()


def test_hybrid_predicted_pags_final_model(tmp_path):
    table = tmp_path / "table.csv"
    synthetic_table().to_csv(table, index=False)
    bundle = fit_final_model(
        table,
        tmp_path / "hybrid.joblib",
        config(),
        model_name="elasticnet",
        feature_set="predicted_pags",
    )
    assert bundle.pags_surrogate is not None
    assert "PAGS_HAT" in bundle.feature_builder.feature_columns_
