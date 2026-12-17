from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedKFold


@dataclass(frozen=True)
class GroupSplit:
    repeat: int
    fold: int
    train_index: np.ndarray
    test_index: np.ndarray


def repeated_balanced_group_kfold(
    groups: np.ndarray,
    n_splits: int,
    n_repeats: int,
    random_state: int,
) -> list[GroupSplit]:
    groups = np.asarray(groups)
    unique, counts = np.unique(groups, return_counts=True)
    if len(unique) < n_splits:
        raise ValueError(f"Need at least {n_splits} groups, found {len(unique)}")
    splits: list[GroupSplit] = []
    for repeat in range(n_repeats):
        rng = np.random.default_rng(random_state + repeat)
        tie_break = rng.random(len(unique))
        order = np.lexsort((tie_break, -counts))
        fold_groups: list[list[object]] = [[] for _ in range(n_splits)]
        fold_sizes = np.zeros(n_splits, dtype=int)
        for index in order:
            lightest = np.flatnonzero(fold_sizes == fold_sizes.min())
            fold = int(rng.choice(lightest))
            fold_groups[fold].append(unique[index])
            fold_sizes[fold] += counts[index]
        for fold, held_out in enumerate(fold_groups):
            test_mask = np.isin(groups, held_out)
            splits.append(
                GroupSplit(
                    repeat=repeat,
                    fold=fold,
                    train_index=np.flatnonzero(~test_mask),
                    test_index=np.flatnonzero(test_mask),
                )
            )
    return splits


def repeated_row_kfold(
    n_rows: int,
    n_splits: int,
    n_repeats: int,
    random_state: int,
) -> list[GroupSplit]:
    """Original-paper-style ordinary repeated K-fold over individual rows."""
    splitter = RepeatedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    result = []
    for index, (train_index, test_index) in enumerate(splitter.split(np.arange(n_rows))):
        result.append(
            GroupSplit(
                repeat=index // n_splits,
                fold=index % n_splits,
                train_index=train_index,
                test_index=test_index,
            )
        )
    return result


def split_fit_calibration_groups(
    indices: np.ndarray,
    groups: np.ndarray,
    fraction: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    subset_groups = np.unique(groups[indices])
    if len(subset_groups) < 5:
        raise ValueError("At least five training groups are required for group calibration")
    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(subset_groups)
    n_calibration = max(2, int(np.ceil(len(shuffled) * fraction)))
    n_calibration = min(n_calibration, len(shuffled) - 3)
    calibration_groups = shuffled[:n_calibration]
    calibration_mask = np.isin(groups[indices], calibration_groups)
    return indices[~calibration_mask], indices[calibration_mask]


def split_fit_calibration_rows(
    indices: np.ndarray,
    fraction: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(indices) < 10:
        raise ValueError("At least ten training rows are required for row-wise calibration")
    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(indices)
    n_calibration = max(2, int(np.ceil(len(shuffled) * fraction)))
    n_calibration = min(n_calibration, len(shuffled) - 3)
    return shuffled[n_calibration:], shuffled[:n_calibration]


def composition_cluster_holdout(
    frame: pd.DataFrame,
    groups: np.ndarray,
    composition_columns: list[str],
    n_clusters: int,
    random_state: int,
) -> tuple[list[GroupSplit], pd.DataFrame]:
    static = frame.groupby("design_group", sort=False)[composition_columns].first()
    if len(static) < n_clusters * 2:
        raise ValueError("Too few design groups for requested OOD clusters")
    scaled = StandardScaler().fit_transform(static)
    pca = PCA(n_components=0.95, svd_solver="full").fit_transform(scaled)
    labels = KMeans(n_clusters=n_clusters, n_init=50, random_state=random_state).fit_predict(pca)
    assignments = pd.DataFrame({"design_group": static.index, "ood_cluster": labels})
    counts = assignments.groupby("ood_cluster").size()
    if counts.min() < 2:
        raise ValueError(
            f"Composition clustering produced an undersized OOD cluster: {counts.to_dict()}"
        )
    splits = []
    for cluster in sorted(assignments["ood_cluster"].unique()):
        held_out = assignments.loc[assignments.ood_cluster == cluster, "design_group"]
        mask = np.isin(groups, held_out)
        splits.append(
            GroupSplit(
                repeat=0,
                fold=int(cluster),
                train_index=np.flatnonzero(~mask),
                test_index=np.flatnonzero(mask),
            )
        )
    return splits, assignments
