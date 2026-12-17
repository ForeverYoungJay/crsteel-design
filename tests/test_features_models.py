from __future__ import annotations

import numpy as np
import pandas as pd

from crsteel.data import DataSchema
from crsteel.features import FeatureBuilder
from crsteel.models import CurveConformalCalibrator
from crsteel.models import model_and_grid
from crsteel.splits import (
    composition_cluster_holdout,
    repeated_balanced_group_kfold,
    repeated_row_kfold,
)


def test_phase_delta_and_constant_filtering():
    frame = pd.DataFrame(
        {
            "wFe": [90.0, 89.0],
            "wC": [0.1, 0.2],
            "Normal": [1050, 1000],
            "Temper1": [780, 750],
            "Temper2": [0, 700],
            "TTTemp": [25, 600],
            "A3_Temperature_C": [850, 830],
            "Ms_C": [300, 280],
            "T1_VPV_FCC": [1.0, 0.9],
            "T2_VPV_FCC": [0.0, 0.1],
            "T1_VPV_ZERO": [0.0, 0.0],
            "T2_VPV_ZERO": [0.0, 0.0],
        }
    )
    builder = FeatureBuilder(DataSchema(), feature_set="phase_delta")
    transformed = builder.fit_transform(frame)
    assert "THERMO_DELTA_VPV_FCC" in transformed.columns
    assert "T1_VPV_ZERO" not in transformed.columns
    np.testing.assert_allclose(transformed["THERMO_DELTA_VPV_FCC"], [-1.0, -0.8])


def test_group_splits_never_leak():
    groups = np.repeat(["A", "B", "C", "D", "E"], [2, 3, 2, 4, 1])
    splits = repeated_balanced_group_kfold(groups, n_splits=5, n_repeats=2, random_state=7)
    assert len(splits) == 10
    for split in splits:
        assert set(groups[split.train_index]).isdisjoint(groups[split.test_index])


def test_original_repeated_fivefold_covers_every_row():
    splits = repeated_row_kfold(50, n_splits=5, n_repeats=10, random_state=1)
    assert len(splits) == 50
    for repeat in range(10):
        held_out = np.concatenate([split.test_index for split in splits if split.repeat == repeat])
        np.testing.assert_array_equal(np.sort(held_out), np.arange(50))


def test_curve_conformal_covers_calibration_groups():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    mean = np.array([0.1, 0.8, 2.2, 2.7])
    groups = np.array(["A", "A", "B", "B"])
    calibrator = CurveConformalCalibrator(alpha=0.1).fit(y, mean, groups)
    lower, upper = calibrator.interval(mean)
    assert np.all(y >= lower)
    assert np.all(y <= upper)


def test_composite_gpr_kernel_fits():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0.0, 1.0, 1.0, 2.0])
    estimator, _ = model_and_grid(
        "gpr", 1, feature_columns=["state", "TTTemp"], temperature_column="TTTemp"
    )
    estimator.set_params(model__optimizer=None).fit(X, y)
    prediction = estimator.predict(X)
    assert prediction.shape == y.shape


def test_composition_cluster_holdout_is_group_disjoint():
    frame = pd.DataFrame(
        {
            "design_group": np.repeat([f"G{i}" for i in range(8)], 2),
            "wC": np.repeat(np.linspace(0.05, 0.2, 8), 2),
            "wCr": np.repeat(np.linspace(8.0, 12.0, 8), 2),
        }
    )
    groups = frame["design_group"].to_numpy()
    splits, assignments = composition_cluster_holdout(
        frame, groups, ["wC", "wCr"], n_clusters=2, random_state=1
    )
    assert len(assignments) == 8
    for split in splits:
        assert set(groups[split.train_index]).isdisjoint(groups[split.test_index])
