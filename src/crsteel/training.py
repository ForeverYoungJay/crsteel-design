from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold

from .data import DataSchema
from .features import FEATURE_SETS, FeatureBuilder, make_feature_builder
from .metrics import regression_metrics, summarize_folds
from .models import (
    CurveConformalCalibrator,
    model_and_grid,
    predict_mean_std,
    tune_grouped,
    tune_rowwise,
)
from .ood import CompositionOODDetector, ood_labels
from .pags import PAGSSurrogate, add_pags_predictions
from .splits import (
    composition_cluster_holdout,
    repeated_balanced_group_kfold,
    repeated_row_kfold,
    split_fit_calibration_groups,
    split_fit_calibration_rows,
)


@dataclass
class ModelBundle:
    model_name: str
    feature_builder: FeatureBuilder
    estimator: object
    calibrator: CurveConformalCalibrator
    ood_detector: CompositionOODDetector
    schema: DataSchema
    best_params: dict
    training_temperature_max: float
    calibration_method: str = "grouped_oof_curve_conformal"
    pags_surrogate: PAGSSurrogate | None = None


def _load_and_filter(table_csv: str | Path, cfg: dict) -> pd.DataFrame:
    frame = pd.read_csv(table_csv)
    data_cfg = cfg["data"]
    maximum = float(data_cfg.get("main_max_temperature_c", 650.0))
    temperature = data_cfg.get("temperature_column", "TTTemp")
    frame = frame[pd.to_numeric(frame[temperature]) <= maximum].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows remain after temperature filtering")
    return frame


def _fit_one(
    model_name: str,
    builder: FeatureBuilder,
    frame: pd.DataFrame,
    fit_idx: np.ndarray,
    calibration_idx: np.ndarray,
    cfg: dict,
    seed: int,
    rowwise_protocol: bool = False,
):
    target = builder.schema.target_column
    group_column = "design_group"
    fit_frame = frame.iloc[fit_idx].copy()
    calibration_frame = frame.iloc[calibration_idx].copy()
    pags_surrogate = None
    if builder.feature_set == "predicted_pags":
        pags_surrogate = PAGSSurrogate(
            schema=builder.schema,
            target_column=builder.pags_column,
            n_estimators=int(cfg["training"].get("pags_n_estimators", 300)),
            min_samples_leaf=int(cfg["training"].get("pags_min_samples_leaf", 2)),
            random_state=seed,
        )
        fit_pags_mean, fit_pags_std = pags_surrogate.cross_fitted_predictions(
            fit_frame, int(cfg["validation"].get("inner_splits", 4))
        )
        fit_frame = add_pags_predictions(fit_frame, fit_pags_mean, fit_pags_std)
        pags_surrogate.fit(frame.iloc[fit_idx], calibrate=True)
        cal_pags_mean, cal_pags_std = pags_surrogate.predict(
            calibration_frame, return_std=True
        )
        calibration_frame = add_pags_predictions(
            calibration_frame, cal_pags_mean, cal_pags_std
        )
    builder.fit(fit_frame)
    X_fit = builder.transform(fit_frame).to_numpy()
    X_cal = builder.transform(calibration_frame).to_numpy()
    y_fit = fit_frame[target].to_numpy(float)
    y_cal = calibration_frame[target].to_numpy(float)
    groups_fit = fit_frame[group_column].to_numpy()
    groups_cal = calibration_frame[group_column].to_numpy()
    estimator, grid = model_and_grid(
        model_name,
        seed,
        int(cfg["training"].get("n_jobs", -1)),
        builder.feature_columns_,
        builder.schema.temperature_column,
    )
    if rowwise_protocol:
        estimator, params, tuning_score = tune_rowwise(
            estimator,
            grid,
            X_fit,
            y_fit,
            int(cfg["validation"].get("inner_splits", 4)),
            seed,
        )
    else:
        estimator, params, tuning_score = tune_grouped(
            estimator,
            grid,
            X_fit,
            y_fit,
            groups_fit,
            int(cfg["validation"].get("inner_splits", 4)),
        )
    cal_mean, cal_std = predict_mean_std(estimator, X_cal)
    calibrator = CurveConformalCalibrator(alpha=float(cfg["validation"].get("interval_alpha", 0.1)))
    calibration_groups = np.arange(len(y_cal)) if rowwise_protocol else groups_cal
    calibrator.fit(y_cal, cal_mean, calibration_groups, cal_std)
    return estimator, calibrator, params, tuning_score, pags_surrogate


def benchmark(
    table_csv: str | Path,
    output_dir: str | Path,
    cfg: dict,
    feature_sets: list[str] | None = None,
    models: list[str] | None = None,
    split_mode: str | None = None,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    schema = DataSchema.from_config(cfg["data"])
    frame = _load_and_filter(table_csv, cfg)
    groups = frame["design_group"].to_numpy()
    y = frame[schema.target_column].to_numpy(float)
    validation = cfg["validation"]
    seed = int(validation.get("random_seed", 20260815))
    split_mode = split_mode or validation.get("split_mode", "original_5fold")
    if split_mode == "original_5fold":
        splits = repeated_row_kfold(
            len(frame),
            int(validation.get("outer_splits", 5)),
            int(validation.get("outer_repeats", 10)),
            seed,
        )
    elif split_mode == "grouped":
        splits = repeated_balanced_group_kfold(
            groups,
            int(validation.get("outer_splits", 5)),
            int(validation.get("outer_repeats", 3)),
            seed,
        )
    elif split_mode == "composition_ood":
        splits, assignments = composition_cluster_holdout(
            frame,
            groups,
            schema.composition_columns(frame),
            int(validation.get("ood_clusters", 5)),
            seed,
        )
        assignments.to_csv(output_dir / "ood_cluster_assignments.csv", index=False)
    else:
        raise ValueError(
            "split_mode must be 'original_5fold', 'grouped' or 'composition_ood'"
        )
    feature_sets = feature_sets or [cfg.get("features", {}).get("set", "phase_delta")]
    invalid = sorted(set(feature_sets).difference(FEATURE_SETS))
    if invalid:
        raise ValueError(f"Invalid feature sets: {invalid}")
    models = models or list(cfg["training"].get("models", ["elasticnet", "gpr"]))

    metric_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    for feature_set in feature_sets:
        for model_name in models:
            for split in splits:
                split_seed = seed + split.repeat * 100 + split.fold
                if split_mode == "original_5fold":
                    fit_idx, cal_idx = split_fit_calibration_rows(
                        split.train_index,
                        float(validation.get("calibration_fraction", 0.2)),
                        split_seed,
                    )
                else:
                    fit_idx, cal_idx = split_fit_calibration_groups(
                        split.train_index,
                        groups,
                        float(validation.get("calibration_fraction", 0.2)),
                        split_seed,
                    )
                builder = make_feature_builder(cfg, schema, feature_set)
                estimator, calibrator, params, tuning_score, pags_surrogate = _fit_one(
                    model_name,
                    builder,
                    frame,
                    fit_idx,
                    cal_idx,
                    cfg,
                    split_seed,
                    rowwise_protocol=split_mode == "original_5fold",
                )
                test = frame.iloc[split.test_index].copy()
                if pags_surrogate is not None:
                    pags_mean, pags_std = pags_surrogate.predict(test, return_std=True)
                    test = add_pags_predictions(test, pags_mean, pags_std)
                X_test = builder.transform(test).to_numpy()
                mean, std = predict_mean_std(estimator, X_test)
                lower, upper = calibrator.interval(mean, std)
                detector = CompositionOODDetector(
                    composition_columns=schema.composition_columns(frame),
                    threshold_quantile=float(cfg.get("ood", {}).get("threshold_quantile", 0.95)),
                    pca_variance=float(cfg.get("ood", {}).get("pca_variance", 0.95)),
                ).fit(frame.iloc[fit_idx])
                ood_ratio = detector.score_ratio(test)
                metrics = regression_metrics(
                    y[split.test_index], mean, groups[split.test_index], lower, upper
                )
                metrics.update(
                    {
                        "feature_set": feature_set,
                        "model": model_name,
                        "repeat": split.repeat,
                        "fold": split.fold,
                        "tuning_macro_mae": tuning_score,
                        "mean_ood_ratio": float(np.mean(ood_ratio)),
                        "best_params": json.dumps(params, sort_keys=True),
                    }
                )
                metric_rows.append(metrics)
                pred = test[[schema.id_column, "design_group", schema.temperature_column, schema.target_column]].copy()
                pred["feature_set"] = feature_set
                pred["model"] = model_name
                pred["repeat"] = split.repeat
                pred["fold"] = split.fold
                pred["prediction"] = mean
                pred["lower"] = lower
                pred["upper"] = upper
                pred["predictive_std"] = std if std is not None else np.nan
                pred["ood_ratio"] = ood_ratio
                pred["ood_label"] = ood_labels(ood_ratio)
                prediction_frames.append(pred)

    metrics_frame = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = summarize_folds(metrics_frame)
    metrics_frame.to_csv(output_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    summary.to_csv(output_dir / "benchmark_summary.csv", index=False)
    metadata = {
        "table": str(Path(table_csv).resolve()),
        "rows": len(frame),
        "design_groups": int(frame["design_group"].nunique()),
        "feature_sets": feature_sets,
        "models": models,
        "outer_splits": int(validation.get("outer_splits", 5)),
        "outer_repeats": int(validation.get("outer_repeats", 3)),
        "split_mode": split_mode,
    }
    with (output_dir / "benchmark_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    return metadata


def evaluate_high_temperature(
    table_csv: str | Path,
    bundle_path: str | Path,
    output_dir: str | Path,
) -> dict:
    bundle: ModelBundle = joblib.load(bundle_path)
    frame = pd.read_csv(table_csv)
    temperature = bundle.schema.temperature_column
    target = bundle.schema.target_column
    high = frame[pd.to_numeric(frame[temperature]) > bundle.training_temperature_max].copy()
    if high.empty:
        raise ValueError("No rows above the model training-temperature boundary")
    if bundle.pags_surrogate is not None:
        pags_mean, pags_std = bundle.pags_surrogate.predict(high, return_std=True)
        high = add_pags_predictions(high, pags_mean, pags_std)
    X = bundle.feature_builder.transform(high).to_numpy()
    mean, std = predict_mean_std(bundle.estimator, X)
    lower, upper = bundle.calibrator.interval(mean, std)
    ratio = bundle.ood_detector.score_ratio(high)
    high["prediction"] = mean
    high["lower"] = lower
    high["upper"] = upper
    high["predictive_std"] = std if std is not None else np.nan
    high["ood_ratio"] = ratio
    high["ood_label"] = ood_labels(ratio)
    rows = []
    for test_temperature, group in high.groupby(temperature):
        if len(group) < 3:
            rows.append(
                {
                    "temperature_c": test_temperature,
                    "n": len(group),
                    "status": "case_only_n_lt_3",
                }
            )
            continue
        metrics = regression_metrics(
            group[target].to_numpy(float),
            group["prediction"].to_numpy(float),
            group["design_group"].to_numpy(),
            group["lower"].to_numpy(float),
            group["upper"].to_numpy(float),
        )
        rows.append({"temperature_c": test_temperature, "n": len(group), "status": "evaluated", **metrics})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    high.to_csv(output_dir / "high_temperature_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(output_dir / "high_temperature_metrics.csv", index=False)
    metadata = {"rows": len(high), "temperatures": sorted(high[temperature].unique().tolist())}
    with (output_dir / "high_temperature_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata


def fit_final_model(
    table_csv: str | Path,
    output_path: str | Path,
    cfg: dict,
    model_name: str | None = None,
    feature_set: str | None = None,
) -> ModelBundle:
    schema = DataSchema.from_config(cfg["data"])
    frame = _load_and_filter(table_csv, cfg)
    groups = frame["design_group"].to_numpy()
    seed = int(cfg["validation"].get("random_seed", 20260815))
    model_name = model_name or cfg["training"].get("primary_model", "gpr")
    builder = make_feature_builder(cfg, schema, feature_set)
    training_frame = frame.copy()
    pags_surrogate = None
    if builder.feature_set == "predicted_pags":
        pags_surrogate = PAGSSurrogate(
            schema=schema,
            target_column=builder.pags_column,
            n_estimators=int(cfg["training"].get("pags_n_estimators", 300)),
            min_samples_leaf=int(cfg["training"].get("pags_min_samples_leaf", 2)),
            random_state=seed + 9999,
        )
        pags_mean, pags_std = pags_surrogate.cross_fitted_predictions(
            training_frame, int(cfg["validation"].get("outer_splits", 5))
        )
        training_frame = add_pags_predictions(training_frame, pags_mean, pags_std)
        pags_surrogate.fit(frame, calibrate=True)
    builder.fit(training_frame)
    X = builder.transform(training_frame).to_numpy()
    y = frame[schema.target_column].to_numpy(float)
    base, grid = model_and_grid(
        model_name,
        seed + 9999,
        int(cfg["training"].get("n_jobs", -1)),
        builder.feature_columns_,
        schema.temperature_column,
    )
    protocol = cfg["validation"].get("split_mode", "original_5fold")
    if protocol == "original_5fold":
        estimator, params, _ = tune_rowwise(
            base,
            grid,
            X,
            y,
            int(cfg["validation"].get("inner_splits", 4)),
            seed + 9999,
        )
    else:
        estimator, params, _ = tune_grouped(
            base,
            grid,
            X,
            y,
            groups,
            int(cfg["validation"].get("inner_splits", 4)),
        )
    folds = min(int(cfg["validation"].get("outer_splits", 5)), len(np.unique(groups)))
    cv = (
        KFold(n_splits=folds, shuffle=True, random_state=seed + 9999)
        if protocol == "original_5fold"
        else GroupKFold(n_splits=folds)
    )
    oof_mean = np.full(len(frame), np.nan)
    oof_std = np.full(len(frame), np.nan)
    has_std = True
    split_iterator = cv.split(X, y) if protocol == "original_5fold" else cv.split(X, y, groups)
    for train_idx, valid_idx in split_iterator:
        fold_model = clone(base).set_params(**params).fit(X[train_idx], y[train_idx])
        mean, std = predict_mean_std(fold_model, X[valid_idx])
        oof_mean[valid_idx] = mean
        if std is None:
            has_std = False
        else:
            oof_std[valid_idx] = std
    calibration_groups = np.arange(len(y)) if protocol == "original_5fold" else groups
    calibrator = CurveConformalCalibrator(
        alpha=float(cfg["validation"].get("interval_alpha", 0.1))
    ).fit(y, oof_mean, calibration_groups, oof_std if has_std else None)
    detector = CompositionOODDetector(
        composition_columns=schema.composition_columns(frame),
        threshold_quantile=float(cfg.get("ood", {}).get("threshold_quantile", 0.95)),
        pca_variance=float(cfg.get("ood", {}).get("pca_variance", 0.95)),
    ).fit(frame)
    bundle = ModelBundle(
        model_name=model_name,
        feature_builder=builder,
        estimator=estimator,
        calibrator=calibrator,
        ood_detector=detector,
        schema=schema,
        best_params=params,
        training_temperature_max=float(cfg["data"].get("main_max_temperature_c", 650.0)),
        pags_surrogate=pags_surrogate,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    return bundle
