from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from .data import DataQualityError, DataSchema


@dataclass
class PAGSSurrogate:
    schema: DataSchema
    target_column: str = "PAGS"
    n_estimators: int = 500
    min_samples_leaf: int = 2
    random_state: int = 20260815
    feature_columns_: list[str] = field(default_factory=list, init=False)
    estimator_: Pipeline | None = field(default=None, init=False)
    residual_scale_: float = field(default=0.0, init=False)

    def _static_designs(self, frame: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
        if "design_group" not in frame.columns:
            raise DataQualityError("PAGS surrogate requires design_group")
        columns = self.schema.composition_columns(frame) + list(self.schema.process_columns)
        if require_target:
            columns.append(self.target_column)
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise DataQualityError(f"PAGS surrogate missing columns: {missing}")
        if require_target:
            inconsistent = frame.groupby("design_group")[self.target_column].nunique(dropna=False)
            if (inconsistent > 1).any():
                bad = inconsistent[inconsistent > 1].index.tolist()
                raise DataQualityError(f"PAGS varies within design_group: {bad}")
        return frame.groupby("design_group", sort=False)[columns].first()

    def _new_estimator(self, seed: int) -> Pipeline:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=self.n_estimators,
                        min_samples_leaf=self.min_samples_leaf,
                        max_features=0.8,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def fit(self, frame: pd.DataFrame, calibrate: bool = True) -> "PAGSSurrogate":
        static = self._static_designs(frame, require_target=True)
        self.feature_columns_ = self.schema.composition_columns(static) + list(self.schema.process_columns)
        X = static[self.feature_columns_].to_numpy(float)
        y = static[self.target_column].to_numpy(float)
        if len(static) < 5:
            raise DataQualityError("PAGS surrogate requires at least five independent designs")
        if calibrate:
            folds = min(5, len(static))
            oof = np.full(len(static), np.nan)
            splitter = KFold(n_splits=folds, shuffle=True, random_state=self.random_state)
            for fold, (train_index, valid_index) in enumerate(splitter.split(X)):
                estimator = self._new_estimator(self.random_state + fold + 1)
                estimator.fit(X[train_index], y[train_index])
                oof[valid_index] = estimator.predict(X[valid_index])
            self.residual_scale_ = float(np.sqrt(np.mean((y - oof) ** 2)))
        self.estimator_ = self._new_estimator(self.random_state).fit(X, y)
        return self

    def predict(self, frame: pd.DataFrame, return_std: bool = False):
        if self.estimator_ is None:
            raise RuntimeError("PAGS surrogate has not been fitted")
        missing = [column for column in self.feature_columns_ if column not in frame.columns]
        if missing:
            raise DataQualityError(f"Cannot predict PAGS; missing columns: {missing}")
        X = frame[self.feature_columns_].to_numpy(float)
        transformed = self.estimator_.named_steps["imputer"].transform(X)
        forest = self.estimator_.named_steps["model"]
        tree_predictions = np.vstack([tree.predict(transformed) for tree in forest.estimators_])
        mean = tree_predictions.mean(axis=0)
        if not return_std:
            return mean
        epistemic = tree_predictions.std(axis=0, ddof=1)
        std = np.sqrt(epistemic**2 + self.residual_scale_**2)
        return mean, std

    def cross_fitted_predictions(
        self,
        frame: pd.DataFrame,
        n_splits: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        static = self._static_designs(frame, require_target=True)
        columns = self.schema.composition_columns(static) + list(self.schema.process_columns)
        X = static[columns].to_numpy(float)
        y = static[self.target_column].to_numpy(float)
        folds = min(n_splits, len(static))
        if folds < 2:
            raise DataQualityError("PAGS cross-fitting requires at least two designs")
        means = np.full(len(static), np.nan)
        stds = np.full(len(static), np.nan)
        splitter = KFold(n_splits=folds, shuffle=True, random_state=self.random_state)
        for fold, (train_index, valid_index) in enumerate(splitter.split(X)):
            train_groups = static.index[train_index]
            fold_frame = frame[frame["design_group"].isin(train_groups)]
            surrogate = PAGSSurrogate(
                schema=self.schema,
                target_column=self.target_column,
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state + fold + 1,
            ).fit(fold_frame, calibrate=True)
            valid_frame = static.iloc[valid_index].reset_index()
            mean, std = surrogate.predict(valid_frame, return_std=True)
            means[valid_index] = mean
            stds[valid_index] = std
        mapping_mean = dict(zip(static.index, means, strict=True))
        mapping_std = dict(zip(static.index, stds, strict=True))
        return (
            frame["design_group"].map(mapping_mean).to_numpy(float),
            frame["design_group"].map(mapping_std).to_numpy(float),
        )


def add_pags_predictions(
    frame: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
) -> pd.DataFrame:
    result = frame.copy()
    result["PAGS_HAT"] = np.asarray(mean)
    result["PAGS_HAT_STD"] = np.asarray(std)
    return result
