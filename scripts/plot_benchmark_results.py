"""Render the README figures from the archived Viper benchmark summaries."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results"
FEATURES = {
    "composition_process": "Composition + process",
    "thermo": "Thermo (A3 + Ms)",
    "phase_delta": "Phase fractions + Δ",
    "oracle_pags": "Measured PAGS",
    "predicted_pags": "Predicted PAGS",
}
MODELS = {
    "hist_gb": ("HistGB", "#0F4D92", "o"),
    "gpr": ("Gaussian process", "#327A68", "s"),
    "random_forest": ("Random forest", "#A63D40", "^"),
}


def read_summary(name):
    return pd.read_csv(RESULTS / f"{name}.csv").set_index(["feature_set", "model"])


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def plot_rowwise():
    summary = read_summary("row-wise")
    fig, ax = plt.subplots(figsize=(8.3, 4.0), layout="constrained")
    positions = np.arange(len(FEATURES))
    for offset, (model, (label, color, marker)) in zip((-0.22, 0, 0.22), MODELS.items()):
        rows = summary.xs(model, level="model").loc[list(FEATURES)]
        ax.errorbar(
            rows["mae_row_mean"], positions + offset, xerr=rows["mae_row_std"],
            fmt=marker, color=color, markersize=5, capsize=2, label=label,
        )

    ax.set_yticks(positions, FEATURES.values())
    ax.invert_yaxis()
    ax.set(xlabel="Row-wise MAE (MPa) · mean ± 1 SD across 50 folds", xlim=(0, None))
    ax.grid(axis="x", color="#DCE3EA")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    save(fig, "row-wise-mae")


def plot_generalization():
    grouped = read_summary("grouped")
    ood = read_summary("composition-ood")
    cases = [(feature, model) for model in ("hist_gb", "gpr")
             for feature in ("phase_delta", "predicted_pags")]
    labels = [f"{MODELS[model][0]} · {FEATURES[feature]}" for feature, model in cases]
    positions = np.arange(len(cases))
    fig, (error_ax, coverage_ax) = plt.subplots(
        ncols=2, sharey=True, figsize=(10.2, 3.5), layout="constrained",
    )

    for ax, metric, scale in (
        (error_ax, "mae_group_macro_mean", 1),
        (coverage_ax, "point_coverage_mean", 100),
    ):
        grouped_values = grouped.loc[cases, metric].to_numpy() * scale
        ood_values = ood.loc[cases, metric].to_numpy() * scale
        ax.hlines(positions, np.minimum(grouped_values, ood_values),
                  np.maximum(grouped_values, ood_values), color="#A7B2C0", linewidth=1.5)
        ax.scatter(grouped_values, positions, color="#0F4D92", zorder=3, label="Grouped design holdout")
        ax.scatter(ood_values, positions, color="#A63D40", marker="D", zorder=3,
                   label="Composition-cluster holdout")
        ax.grid(axis="x", color="#DCE3EA")

    error_ax.set_yticks(positions, labels)
    error_ax.invert_yaxis()
    error_ax.set(xlabel="Design-macro MAE (MPa)", xlim=(0, None))
    coverage_ax.set(xlabel="Point coverage (%)", xlim=(0, 100))
    coverage_ax.axvline(90, color="#667283", linestyle="--", label="Nominal 90%")
    handles, legend_labels = coverage_ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside upper center", ncols=3)
    save(fig, "design-generalization")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
    })
    plot_rowwise()
    plot_generalization()
