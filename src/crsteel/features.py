from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import DataQualityError, DataSchema
from .physics import ThermodynamicDescriptorConfig, derive_thermodynamic_descriptors


FEATURE_SETS = (
    "composition_process",
    "thermo",
    "phase",
    "phase_delta",
    "predicted_pags",
    "oracle_pags",
)


@dataclass
class FeatureBuilder:
    schema: DataSchema
    feature_set: str = "phase_delta"
    include_fe: bool = False
    variance_threshold: float = 1e-12
    physics_columns: tuple[str, ...] = ("A3_Temperature_C", "Ms_C")
    pags_column: str = "PAGS"
    predicted_pags_column: str = "PAGS_HAT"
    predicted_pags_std_column: str = "PAGS_HAT_STD"
    matrix_phases: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"T1": ("FCC",), "T2": ("BCC_FE",)}
    )
    feature_columns_: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set {self.feature_set}; choose from {FEATURE_SETS}")

    def _augment(self, frame: pd.DataFrame) -> pd.DataFrame:
        data = derive_thermodynamic_descriptors(
            frame,
            ThermodynamicDescriptorConfig(matrix_phases=self.matrix_phases),
        )
        if "Temper2" in data.columns:
            data["has_second_temper"] = (pd.to_numeric(data["Temper2"]) > 0).astype(float)

        return data

    def candidate_columns(self, frame: pd.DataFrame) -> list[str]:
        composition = self.schema.composition_columns(frame)
        if not self.include_fe:
            composition = [c for c in composition if c.lower() != "wfe"]
        process = [c for c in self.schema.process_columns if c in frame.columns]
        columns = composition + process
        if "has_second_temper" in frame.columns:
            columns.append("has_second_temper")
        columns.append(self.schema.temperature_column)

        if self.feature_set in {"thermo", "phase", "phase_delta", "predicted_pags", "oracle_pags"}:
            columns.extend([c for c in self.physics_columns if c in frame.columns])
        if self.feature_set in {"phase", "phase_delta", "predicted_pags", "oracle_pags"}:
            columns.extend(
                c for c in frame.columns if any(c.startswith(prefix) for prefix in self.schema.phase_prefixes)
            )
        if self.feature_set in {"phase_delta", "predicted_pags", "oracle_pags"}:
            columns.extend(c for c in frame.columns if c.startswith("THERMO_"))
        if self.feature_set == "predicted_pags":
            required = [self.predicted_pags_column, self.predicted_pags_std_column]
            missing = [c for c in required if c not in frame.columns]
            if missing:
                raise DataQualityError(f"Predicted PAGS feature requested but missing: {missing}")
            columns.extend(required)
        if self.feature_set == "oracle_pags":
            if self.pags_column not in frame.columns:
                raise DataQualityError(f"Oracle PAGS feature requested but {self.pags_column} is absent")
            columns.append(self.pags_column)
        return list(dict.fromkeys(columns))

    def fit(self, frame: pd.DataFrame) -> "FeatureBuilder":
        augmented = self._augment(frame)
        candidates = self.candidate_columns(augmented)
        missing = [c for c in candidates if c not in augmented.columns]
        if missing:
            raise DataQualityError(f"Missing feature columns: {missing}")
        numeric = augmented[candidates].apply(pd.to_numeric, errors="raise")
        variances = numeric.var(axis=0, ddof=0)
        self.feature_columns_ = [
            c for c in candidates if np.isfinite(variances[c]) and variances[c] > self.variance_threshold
        ]
        if not self.feature_columns_:
            raise DataQualityError("No non-constant features remain")
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.feature_columns_:
            raise RuntimeError("FeatureBuilder must be fitted before transform")
        augmented = self._augment(frame)
        missing = [c for c in self.feature_columns_ if c not in augmented.columns]
        if missing:
            raise DataQualityError(
                "Candidate/model table lacks required deployable features: " + ", ".join(missing)
            )
        return augmented[self.feature_columns_].apply(pd.to_numeric, errors="raise")

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)


def make_feature_builder(cfg: dict, schema: DataSchema, feature_set: str | None = None) -> FeatureBuilder:
    data_cfg = cfg.get("data", {})
    feature_cfg = cfg.get("features", {})
    return FeatureBuilder(
        schema=schema,
        feature_set=feature_set or feature_cfg.get("set", "phase_delta"),
        include_fe=bool(feature_cfg.get("include_fe", False)),
        variance_threshold=float(feature_cfg.get("variance_threshold", 1e-12)),
        physics_columns=tuple(data_cfg.get("physics_columns", ["A3_Temperature_C", "Ms_C"])),
        pags_column=data_cfg.get("pags_column", "PAGS"),
        matrix_phases={
            state: tuple(phases)
            for state, phases in data_cfg.get(
                "matrix_phases", {"T1": ["FCC"], "T2": ["BCC_FE"]}
            ).items()
        },
    )
