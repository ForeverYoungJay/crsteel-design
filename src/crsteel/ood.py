from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


@dataclass
class CompositionOODDetector:
    composition_columns: list[str]
    threshold_quantile: float = 0.95
    pca_variance: float = 0.95
    scaler_: StandardScaler | None = None
    pca_: PCA | None = None
    neighbors_: NearestNeighbors | None = None
    threshold_: float | None = None

    def _unique_designs(self, frame: pd.DataFrame) -> pd.DataFrame:
        if "design_group" in frame.columns:
            return frame.groupby("design_group", sort=False)[self.composition_columns].first()
        return frame[self.composition_columns].drop_duplicates()

    def fit(self, frame: pd.DataFrame) -> "CompositionOODDetector":
        unique = self._unique_designs(frame).apply(pd.to_numeric, errors="raise")
        if len(unique) < 3:
            raise ValueError("OOD detector needs at least three unique designs")
        self.scaler_ = StandardScaler().fit(unique)
        scaled = self.scaler_.transform(unique)
        max_components = min(scaled.shape[0] - 1, scaled.shape[1])
        self.pca_ = PCA(n_components=self.pca_variance, svd_solver="full").fit(scaled)
        reduced = self.pca_.transform(scaled)
        if reduced.shape[1] > max_components:
            reduced = reduced[:, :max_components]
        self.neighbors_ = NearestNeighbors(n_neighbors=2).fit(reduced)
        distances, _ = self.neighbors_.kneighbors(reduced, n_neighbors=2)
        leave_one_out = distances[:, 1]
        self.threshold_ = float(np.quantile(leave_one_out, self.threshold_quantile))
        return self

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if any(obj is None for obj in (self.scaler_, self.pca_, self.neighbors_, self.threshold_)):
            raise RuntimeError("OOD detector has not been fitted")
        values = frame[self.composition_columns].apply(pd.to_numeric, errors="raise")
        reduced = self.pca_.transform(self.scaler_.transform(values))
        distance, _ = self.neighbors_.kneighbors(reduced, n_neighbors=1)
        return distance[:, 0]

    def score_ratio(self, frame: pd.DataFrame) -> np.ndarray:
        return self.score(frame) / max(float(self.threshold_), np.finfo(float).eps)


def ood_labels(ratio: np.ndarray) -> np.ndarray:
    ratio = np.asarray(ratio)
    return np.where(ratio <= 1.0, "in_domain", np.where(ratio <= 1.5, "near_ood", "far_ood"))

