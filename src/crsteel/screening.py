from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import qmc

from .ood import ood_labels
from .training import ModelBundle
from .models import predict_mean_std
from .pags import add_pags_predictions


def generate_candidates(design_cfg: dict, output_csv: str | Path) -> pd.DataFrame:
    n = int(design_cfg.get("samples", 1024))
    seed = int(design_cfg.get("seed", 20260815))
    bounds = design_cfg.get("bounds", {})
    discrete = design_cfg.get("discrete", {})
    balance = design_cfg.get("balance_element", "wFe")
    continuous_columns = list(bounds)
    sampler = qmc.Sobol(d=len(continuous_columns), scramble=True, seed=seed)
    power = int(np.ceil(np.log2(max(n, 2))))
    unit = sampler.random_base2(power)[:n]
    lower = np.array([float(bounds[c][0]) for c in continuous_columns])
    upper = np.array([float(bounds[c][1]) for c in continuous_columns])
    values = qmc.scale(unit, lower, upper)
    frame = pd.DataFrame(values, columns=continuous_columns)
    rng = np.random.default_rng(seed)
    for column, choices in discrete.items():
        if not choices:
            raise ValueError(f"Discrete variable {column} has no choices")
        frame[column] = rng.choice(choices, size=n)
    composition_columns = [c for c in frame.columns if c.startswith("w")]
    if balance in composition_columns:
        raise ValueError(f"Balance element {balance} must not also be sampled")
    frame[balance] = 100.0 - frame[composition_columns].sum(axis=1)
    frame.insert(0, "candidate_id", [f"C{i:06d}" for i in range(1, len(frame) + 1)])
    frame = frame[frame[balance] > 0].reset_index(drop=True)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_csv, index=False)
    return frame


def run_external_calphad(
    input_csv: str | Path,
    output_csv: str | Path,
    command_template: str,
) -> None:
    """Run a user-supplied CALPHAD adapter without invoking a shell.

    The adapter must read the generated candidate CSV and write one enriched row
    per candidate containing A3, Ms and T1/T2 phase columns.
    """
    command = command_template.format(input=str(input_csv), output=str(output_csv))
    subprocess.run(shlex.split(command), check=True)
    if not Path(output_csv).exists():
        raise RuntimeError("CALPHAD adapter completed without creating its output CSV")


def apply_physics_constraints(frame: pd.DataFrame, constraints: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    accepted = np.ones(len(frame), dtype=bool)
    reasons = [[] for _ in range(len(frame))]

    margin = constraints.get("a3_margin_min_c")
    if margin is not None and {"Normal", "A3_Temperature_C"}.issubset(frame.columns):
        failed = (frame["Normal"] - frame["A3_Temperature_C"]) < float(margin)
        accepted &= ~failed.to_numpy()
        for idx in np.flatnonzero(failed):
            reasons[idx].append("insufficient_A3_margin")

    ms_range = constraints.get("ms_range_c")
    if ms_range is not None and "Ms_C" in frame.columns:
        failed = ~frame["Ms_C"].between(float(ms_range[0]), float(ms_range[1]))
        accepted &= ~failed.to_numpy()
        for idx in np.flatnonzero(failed):
            reasons[idx].append("Ms_out_of_range")

    for column, interval in constraints.get("phase_bounds", {}).items():
        if column not in frame.columns:
            raise ValueError(f"Constraint column missing from CALPHAD-enriched candidates: {column}")
        failed = ~frame[column].between(float(interval[0]), float(interval[1]))
        accepted &= ~failed.to_numpy()
        for idx in np.flatnonzero(failed):
            reasons[idx].append(f"{column}_out_of_range")

    annotated = frame.copy()
    annotated["physics_accepted"] = accepted
    annotated["physics_rejection_reason"] = [";".join(items) for items in reasons]
    return annotated[accepted].copy(), annotated[~accepted].copy()


def screen_candidates(
    bundle_path: str | Path,
    enriched_candidates_csv: str | Path,
    output_csv: str | Path,
    target_temperature_c: float,
    constraints: dict | None = None,
    objective: str = "lcb",
    target_ys_mpa: float | None = None,
    max_ood_ratio: float = 1.5,
) -> pd.DataFrame:
    bundle: ModelBundle = joblib.load(bundle_path)
    candidates = pd.read_csv(enriched_candidates_csv)
    accepted, rejected = apply_physics_constraints(candidates, constraints or {})
    if accepted.empty:
        raise ValueError("All candidates were rejected by physics constraints")
    accepted[bundle.schema.temperature_column] = float(target_temperature_c)
    if bundle.pags_surrogate is not None:
        pags_mean, pags_std = bundle.pags_surrogate.predict(accepted, return_std=True)
        accepted = add_pags_predictions(accepted, pags_mean, pags_std)
    X = bundle.feature_builder.transform(accepted).to_numpy()
    mean, std = predict_mean_std(bundle.estimator, X)
    lower, upper = bundle.calibrator.interval(mean, std)
    ood_ratio = bundle.ood_detector.score_ratio(accepted)
    accepted["prediction_ys_mpa"] = mean
    accepted["prediction_lower_mpa"] = lower
    accepted["prediction_upper_mpa"] = upper
    accepted["predictive_std"] = std if std is not None else np.nan
    accepted["ood_ratio"] = ood_ratio
    accepted["ood_label"] = ood_labels(ood_ratio)
    accepted["applicability_accepted"] = ood_ratio <= float(max_ood_ratio)

    if objective == "lcb":
        accepted["screening_score"] = lower
        ascending = False
    elif objective == "target":
        if target_ys_mpa is None:
            raise ValueError("target_ys_mpa is required for target screening")
        accepted["target_absolute_error_mpa"] = np.abs(mean - float(target_ys_mpa))
        accepted["target_worst_case_error_mpa"] = np.maximum(
            np.abs(lower - float(target_ys_mpa)), np.abs(upper - float(target_ys_mpa))
        )
        accepted["screening_score"] = -accepted["target_worst_case_error_mpa"]
        ascending = False
    else:
        raise ValueError("objective must be 'lcb' or 'target'")

    accepted = accepted.sort_values(
        ["applicability_accepted", "screening_score"], ascending=[False, ascending]
    ).reset_index(drop=True)
    accepted["rank"] = np.arange(1, len(accepted) + 1)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    accepted.to_csv(output_csv, index=False)
    if not rejected.empty:
        rejected.to_csv(output_csv.with_name(output_csv.stem + "_physics_rejected.csv"), index=False)
    return accepted
