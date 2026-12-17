from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupKFold, KFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def _scaled(model: Any) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


class SubsetKernel(Kernel):
    """Apply a scikit-learn kernel to selected feature dimensions."""

    def __init__(self, base_kernel: Kernel, active_dims: tuple[int, ...]):
        self.base_kernel = base_kernel
        self.active_dims = active_dims

    def __call__(self, X, Y=None, eval_gradient=False):
        X_sub = np.asarray(X)[:, self.active_dims]
        Y_sub = None if Y is None else np.asarray(Y)[:, self.active_dims]
        return self.base_kernel(X_sub, Y_sub, eval_gradient=eval_gradient)

    def diag(self, X):
        return self.base_kernel.diag(np.asarray(X)[:, self.active_dims])

    def is_stationary(self):
        return self.base_kernel.is_stationary()

    def __repr__(self):
        return f"SubsetKernel({self.base_kernel!r}, dims={self.active_dims!r})"


def model_and_grid(
    name: str,
    random_state: int,
    n_jobs: int = -1,
    feature_columns: list[str] | None = None,
    temperature_column: str = "TTTemp",
) -> tuple[Any, dict]:
    if name == "elasticnet":
        return _scaled(ElasticNet(max_iter=50_000, random_state=random_state)), {
            "model__alpha": [0.1, 1.0, 10.0],
            "model__l1_ratio": [0.1, 0.9],
        }
    if name == "svr":
        return _scaled(SVR(kernel="rbf")), {
            "model__C": [10.0, 100.0, 1000.0],
            "model__gamma": ["scale", 0.1],
        }
    if name == "random_forest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        min_samples_leaf=2,
                        max_features=0.7,
                        random_state=random_state,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        ), {
            "model__min_samples_leaf": [1, 3],
            "model__max_features": [0.5, 1.0],
        }
    if name == "hist_gb":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="squared_error",
                        max_iter=300,
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        ), {
            "model__learning_rate": [0.03, 0.08],
            "model__max_leaf_nodes": [7, 15],
            "model__min_samples_leaf": [5, 10],
        }
    if name == "gpr":
        if not feature_columns or temperature_column not in feature_columns:
            raise ValueError("GPR requires feature columns containing the test temperature")
        temperature_dim = feature_columns.index(temperature_column)
        state_dims = tuple(index for index in range(len(feature_columns)) if index != temperature_dim)
        if not state_dims:
            raise ValueError("GPR requires at least one non-temperature feature")
        k_temperature = SubsetKernel(
            Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=1.5),
            (temperature_dim,),
        )
        k_state = SubsetKernel(
            Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=1.5),
            state_dims,
        )
        kernel = (
            ConstantKernel(1.0, (1e-2, 1e3)) * k_temperature
            + ConstantKernel(1.0, (1e-2, 1e3)) * k_state
            + ConstantKernel(1.0, (1e-2, 1e3)) * k_temperature * k_state
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1e1))
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=0,
            random_state=random_state,
        )
        return _scaled(gp), {
            "model__alpha": [1e-6, 1e-4, 1e-2],
        }
    raise ValueError(f"Unknown model: {name}")


def _macro_mae(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> float:
    errors = []
    for group in np.unique(groups):
        mask = groups == group
        errors.append(float(np.mean(np.abs(y_true[mask] - y_pred[mask]))))
    return float(np.mean(errors))


def tune_grouped(
    estimator: Any,
    grid: dict,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> tuple[Any, dict, float]:
    unique_groups = np.unique(groups)
    folds = min(n_splits, len(unique_groups))
    if folds < 2:
        raise ValueError("Grouped tuning requires at least two groups")
    cv = GroupKFold(n_splits=folds)
    best_score = np.inf
    best_params: dict[str, Any] = {}
    for params in ParameterGrid(grid or {}):
        predictions = np.full(len(y), np.nan)
        for train_idx, valid_idx in cv.split(X, y, groups):
            candidate = clone(estimator).set_params(**params)
            candidate.fit(X[train_idx], y[train_idx])
            predictions[valid_idx] = candidate.predict(X[valid_idx])
        score = _macro_mae(y, predictions, groups)
        if score < best_score:
            best_score = score
            best_params = params
    fitted = clone(estimator).set_params(**best_params)
    fitted.fit(X, y)
    return fitted, best_params, best_score


def tune_rowwise(
    estimator: Any,
    grid: dict,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    random_state: int,
) -> tuple[Any, dict, float]:
    folds = min(n_splits, len(y))
    if folds < 2:
        raise ValueError("Row-wise tuning requires at least two folds")
    cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    best_score = np.inf
    best_params: dict[str, Any] = {}
    for params in ParameterGrid(grid or {}):
        predictions = np.full(len(y), np.nan)
        for train_idx, valid_idx in cv.split(X):
            candidate = clone(estimator).set_params(**params)
            candidate.fit(X[train_idx], y[train_idx])
            predictions[valid_idx] = candidate.predict(X[valid_idx])
        score = float(np.mean(np.abs(y - predictions)))
        if score < best_score:
            best_score = score
            best_params = params
    fitted = clone(estimator).set_params(**best_params)
    fitted.fit(X, y)
    return fitted, best_params, best_score


def predict_mean_std(estimator: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    model = estimator.named_steps.get("model") if hasattr(estimator, "named_steps") else estimator
    transformed = X
    if hasattr(estimator, "named_steps"):
        for step_name, transformer in estimator.steps:
            if step_name == "model":
                break
            transformed = transformer.transform(transformed)
    if isinstance(model, GaussianProcessRegressor):
        mean, std = model.predict(transformed, return_std=True)
        return np.asarray(mean), np.asarray(std)
    if isinstance(model, RandomForestRegressor):
        tree_predictions = np.vstack([tree.predict(transformed) for tree in model.estimators_])
        return tree_predictions.mean(axis=0), tree_predictions.std(axis=0, ddof=1)
    return np.asarray(estimator.predict(X)), None


@dataclass
class CurveConformalCalibrator:
    alpha: float = 0.10
    scale_floor: float = 1e-6
    quantile_: float | None = None
    normalized_: bool = False

    def fit(
        self,
        y_true: np.ndarray,
        mean: np.ndarray,
        groups: np.ndarray,
        std: np.ndarray | None = None,
    ) -> "CurveConformalCalibrator":
        residual = np.abs(np.asarray(y_true) - np.asarray(mean))
        if std is not None:
            residual = residual / np.maximum(np.asarray(std), self.scale_floor)
            self.normalized_ = True
        group_scores = np.array([residual[groups == group].max() for group in np.unique(groups)])
        level = min(1.0, np.ceil((len(group_scores) + 1) * (1 - self.alpha)) / len(group_scores))
        self.quantile_ = float(np.quantile(group_scores, level, method="higher"))
        return self

    def interval(self, mean: np.ndarray, std: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.quantile_ is None:
            raise RuntimeError("Calibrator has not been fitted")
        width = np.full_like(np.asarray(mean, dtype=float), self.quantile_)
        if self.normalized_:
            if std is None:
                raise ValueError("Calibrator requires predictive standard deviations")
            width = self.quantile_ * np.maximum(np.asarray(std), self.scale_floor)
        return np.asarray(mean) - width, np.asarray(mean) + width
