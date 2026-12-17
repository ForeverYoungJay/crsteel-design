from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per_group_mae = []
    per_group_rmse = []
    for group in np.unique(groups):
        mask = groups == group
        per_group_mae.append(mean_absolute_error(y_true[mask], y_pred[mask]))
        per_group_rmse.append(mean_squared_error(y_true[mask], y_pred[mask]) ** 0.5)
    result = {
        "mae_row": float(mean_absolute_error(y_true, y_pred)),
        "rmse_row": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2_row": float(r2_score(y_true, y_pred)),
        "mae_group_macro": float(np.mean(per_group_mae)),
        "rmse_group_macro": float(np.mean(per_group_rmse)),
        "worst_10pct_group_rmse": float(
            np.mean(sorted(per_group_rmse, reverse=True)[: max(1, int(np.ceil(0.1 * len(per_group_rmse))))])
        ),
    }
    if lower is not None and upper is not None:
        lower = np.asarray(lower)
        upper = np.asarray(upper)
        result["point_coverage"] = float(np.mean((y_true >= lower) & (y_true <= upper)))
        result["mean_interval_width"] = float(np.mean(upper - lower))
        curve_coverage = []
        for group in np.unique(groups):
            mask = groups == group
            curve_coverage.append(bool(np.all((y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask]))))
        result["simultaneous_curve_coverage"] = float(np.mean(curve_coverage))
    return result


def summarize_folds(metrics: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        c for c in metrics.columns if c not in {"model", "feature_set", "repeat", "fold", "best_params"}
    ]
    rows = []
    for (feature_set, model), group in metrics.groupby(["feature_set", "model"], dropna=False):
        row = {"feature_set": feature_set, "model": model, "folds": len(group)}
        for column in metric_columns:
            if pd.api.types.is_numeric_dtype(group[column]):
                row[f"{column}_mean"] = float(group[column].mean())
                row[f"{column}_std"] = float(group[column].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["rmse_group_macro_mean", "mae_group_macro_mean"])

