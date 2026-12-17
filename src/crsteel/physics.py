from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ThermodynamicDescriptorConfig:
    states: tuple[str, ...] = ("T1", "T2")
    phase_fraction_token: str = "VPV"
    active_fraction_threshold: float = 1e-8
    matrix_phases: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"T1": ("FCC",), "T2": ("BCC_FE",)}
    )


def _phase_fraction_columns(frame: pd.DataFrame, state: str, token: str) -> dict[str, str]:
    prefix = f"{state}_{token}_"
    return {column.removeprefix(prefix): column for column in frame if column.startswith(prefix)}


def _safe_weighted_stats(fractions: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    denominator = fractions.sum(axis=1)
    numerator = (fractions * values).sum(axis=1)
    mean = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    centered = values - mean[:, None]
    variance_numerator = (fractions * centered**2).sum(axis=1)
    variance = np.divide(
        variance_numerator,
        denominator,
        out=np.zeros_like(variance_numerator),
        where=denominator > 0,
    )
    return mean, variance


def derive_thermodynamic_descriptors(
    frame: pd.DataFrame,
    config: ThermodynamicDescriptorConfig | None = None,
) -> pd.DataFrame:
    """Derive heat-treatment-coupled CALPHAD descriptors.

    Supported optional phase-property convention:
    ``T1_PROP_G__M23C6`` or ``T2_PROP_H__VN``. The part before ``__`` is
    the thermodynamic property and the part after it is the phase name.
    Optional system properties use ``T1_SYS_G`` / ``T2_SYS_G``.
    """
    config = config or ThermodynamicDescriptorConfig()
    data = frame.copy()
    state_descriptors: dict[str, dict[str, str]] = {}

    for state in config.states:
        phase_columns = _phase_fraction_columns(data, state, config.phase_fraction_token)
        if not phase_columns:
            continue
        phases = sorted(phase_columns)
        fractions = data[[phase_columns[p] for p in phases]].apply(pd.to_numeric, errors="raise")
        fraction_values = fractions.to_numpy(float)
        total = fraction_values.sum(axis=1)
        normalized = np.divide(
            fraction_values,
            total[:, None],
            out=np.zeros_like(fraction_values),
            where=total[:, None] > 0,
        )
        entropy = -(normalized * np.log(np.clip(normalized, 1e-15, None))).sum(axis=1)
        simpson = (normalized**2).sum(axis=1)
        active_count = (fraction_values > config.active_fraction_threshold).sum(axis=1)
        matrix_names = set(config.matrix_phases.get(state, ()))
        matrix_indices = [index for index, phase in enumerate(phases) if phase in matrix_names]
        secondary_indices = [index for index, phase in enumerate(phases) if phase not in matrix_names]
        matrix_fraction = (
            fraction_values[:, matrix_indices].sum(axis=1) if matrix_indices else np.zeros(len(data))
        )
        secondary_fraction = (
            fraction_values[:, secondary_indices].sum(axis=1)
            if secondary_indices
            else np.zeros(len(data))
        )
        max_secondary = (
            fraction_values[:, secondary_indices].max(axis=1)
            if secondary_indices
            else np.zeros(len(data))
        )
        descriptors = {
            "PHASE_TOTAL": total,
            "MATRIX_FRACTION": matrix_fraction,
            "SECONDARY_FRACTION": secondary_fraction,
            "ACTIVE_PHASE_COUNT": active_count.astype(float),
            "PHASE_ENTROPY": entropy,
            "PHASE_SIMPSON": simpson,
            "MAX_SECONDARY_FRACTION": max_secondary,
        }
        state_descriptors[state] = {}
        for name, values in descriptors.items():
            column = f"THERMO_{state}_{name}"
            data[column] = values
            state_descriptors[state][name] = column

        property_pattern = re.compile(rf"^{re.escape(state)}_PROP_(.+?)__(.+)$")
        properties: dict[str, dict[str, str]] = {}
        for column in data.columns:
            match = property_pattern.match(column)
            if match:
                properties.setdefault(match.group(1), {})[match.group(2)] = column
        for property_name, property_columns in properties.items():
            usable_phases = [
                phase for phase in phases if phase in property_columns and phase not in matrix_names
            ]
            if not usable_phases:
                continue
            weights = data[[phase_columns[p] for p in usable_phases]].to_numpy(float)
            values = data[[property_columns[p] for p in usable_phases]].apply(
                pd.to_numeric, errors="raise"
            ).to_numpy(float)
            if np.isnan(values[weights > config.active_fraction_threshold]).any():
                raise ValueError(
                    f"Missing active-phase {property_name} values in CALPHAD export for state {state}"
                )
            values = np.nan_to_num(values, nan=0.0)
            weighted_mean, weighted_variance = _safe_weighted_stats(weights, values)
            for suffix, derived in {
                f"{property_name}_SECONDARY_WMEAN": weighted_mean,
                f"{property_name}_SECONDARY_WVAR": weighted_variance,
            }.items():
                column = f"THERMO_{state}_{suffix}"
                data[column] = derived
                state_descriptors[state][suffix] = column

    if len(config.states) >= 2:
        first, second = config.states[:2]
        first_phases = _phase_fraction_columns(data, first, config.phase_fraction_token)
        second_phases = _phase_fraction_columns(data, second, config.phase_fraction_token)
        for phase in sorted(set(first_phases).union(second_phases)):
            first_value = data[first_phases[phase]] if phase in first_phases else 0.0
            second_value = data[second_phases[phase]] if phase in second_phases else 0.0
            data[f"THERMO_DELTA_VPV_{phase}"] = second_value - first_value
            data[f"THERMO_SUM_VPV_{phase}"] = second_value + first_value

        common = set(state_descriptors.get(first, {})).intersection(state_descriptors.get(second, {}))
        for descriptor in sorted(common):
            first_column = state_descriptors[first][descriptor]
            second_column = state_descriptors[second][descriptor]
            data[f"THERMO_DELTA_{descriptor}"] = data[second_column] - data[first_column]
            data[f"THERMO_SUM_{descriptor}"] = data[second_column] + data[first_column]

        first_system = {
            c.removeprefix(f"{first}_SYS_"): c for c in data if c.startswith(f"{first}_SYS_")
        }
        second_system = {
            c.removeprefix(f"{second}_SYS_"): c for c in data if c.startswith(f"{second}_SYS_")
        }
        for property_name in sorted(set(first_system).intersection(second_system)):
            data[f"THERMO_DELTA_SYS_{property_name}"] = (
                data[second_system[property_name]] - data[first_system[property_name]]
            )
            data[f"THERMO_SUM_SYS_{property_name}"] = (
                data[second_system[property_name]] + data[first_system[property_name]]
            )
    return data
