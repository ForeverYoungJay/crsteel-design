from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


class DataQualityError(RuntimeError):
    """Raised when the raw data cannot be frozen without an author decision."""


@dataclass(frozen=True)
class DataSchema:
    id_column: str = "ID"
    temperature_column: str = "TTTemp"
    target_column: str = "YS"
    composition_prefix: str = "w"
    process_columns: tuple[str, ...] = ("Normal", "Temper1", "Temper2")
    phase_prefixes: tuple[str, ...] = ("T1_VPV_", "T2_VPV_")
    signature_decimals: int = 6

    @classmethod
    def from_config(cls, cfg: dict) -> "DataSchema":
        return cls(
            id_column=cfg.get("id_column", "ID"),
            temperature_column=cfg.get("temperature_column", "TTTemp"),
            target_column=cfg.get("target_column", "YS"),
            composition_prefix=cfg.get("composition_prefix", "w"),
            process_columns=tuple(cfg.get("process_columns", ["Normal", "Temper1", "Temper2"])),
            phase_prefixes=tuple(cfg.get("phase_prefixes", ["T1_VPV_", "T2_VPV_"])),
            signature_decimals=int(cfg.get("signature_decimals", 6)),
        )

    def composition_columns(self, frame: pd.DataFrame) -> list[str]:
        return [c for c in frame.columns if c.startswith(self.composition_prefix)]

    def static_columns(self, frame: pd.DataFrame) -> list[str]:
        excluded = {self.id_column, self.temperature_column, self.target_column, "design_group"}
        return [c for c in frame.columns if c not in excluded]


def read_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.empty:
        raise DataQualityError(f"Dataset is empty: {path}")
    return frame


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_values(values: Iterable[object]) -> str:
    serializable = []
    for value in values:
        if isinstance(value, np.generic):
            value = value.item()
        serializable.append(value)
    return json.dumps(serializable, ensure_ascii=False, allow_nan=False)


def audit_dataframe(frame: pd.DataFrame, schema: DataSchema) -> tuple[dict, pd.DataFrame]:
    required = {schema.id_column, schema.temperature_column, schema.target_column}
    missing_required = sorted(required.difference(frame.columns))
    if missing_required:
        raise DataQualityError(f"Missing required columns: {missing_required}")

    static = schema.static_columns(frame)
    conflicts: list[dict] = []
    grouped = frame.groupby(schema.id_column, sort=True, dropna=False)
    for identifier, group in grouped:
        for column in static:
            distinct = group[column].drop_duplicates()
            if len(distinct) > 1:
                observations = (
                    group[[schema.temperature_column, column]]
                    .drop_duplicates()
                    .sort_values(schema.temperature_column)
                )
                conflicts.append(
                    {
                        schema.id_column: identifier,
                        "column": column,
                        "n_values": int(len(distinct)),
                        "values": _json_values(distinct.tolist()),
                        "temperature_value_pairs": observations.to_json(
                            orient="records", force_ascii=False
                        ),
                    }
                )

    composition = schema.composition_columns(frame)
    comp_sum = frame[composition].sum(axis=1) if composition else pd.Series(dtype=float)
    phase_summary = {}
    for prefix in schema.phase_prefixes:
        columns = [c for c in frame.columns if c.startswith(prefix)]
        if columns:
            totals = frame[columns].sum(axis=1)
            phase_summary[prefix] = {
                "columns": len(columns),
                "sum_min": float(totals.min()),
                "sum_max": float(totals.max()),
                "negative_cells": int((frame[columns] < 0).sum().sum()),
            }

    duplicate_id_temperature = int(
        frame.duplicated([schema.id_column, schema.temperature_column]).sum()
    )
    report = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "unique_ids": int(frame[schema.id_column].nunique(dropna=False)),
        "missing_cells": int(frame.isna().sum().sum()),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_id_temperature_rows": duplicate_id_temperature,
        "temperature_counts": {
            str(k): int(v)
            for k, v in frame.groupby(schema.temperature_column).size().items()
        },
        "rows_per_id": {
            "min": int(grouped.size().min()),
            "median": float(grouped.size().median()),
            "max": int(grouped.size().max()),
        },
        "constant_columns": [c for c in frame.columns if frame[c].nunique(dropna=False) <= 1],
        "static_conflict_count": len(conflicts),
        "static_conflict_ids": sorted(
            {int(x[schema.id_column]) if isinstance(x[schema.id_column], np.integer) else x[schema.id_column] for x in conflicts},
            key=str,
        ),
        "composition_sum": {
            "min": float(comp_sum.min()) if len(comp_sum) else None,
            "max": float(comp_sum.max()) if len(comp_sum) else None,
            "rows_outside_99_98_to_100_02": int(
                ((comp_sum < 99.98) | (comp_sum > 100.02)).sum()
            ) if len(comp_sum) else None,
        },
        "phase_summary": phase_summary,
    }
    return report, pd.DataFrame(conflicts)


def write_audit(
    raw_csv: str | Path,
    output_dir: str | Path,
    schema: DataSchema,
) -> dict:
    raw_csv = Path(raw_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = read_csv(raw_csv)
    report, conflicts = audit_dataframe(frame, schema)
    report["source"] = str(raw_csv.resolve())
    report["sha256"] = sha256_file(raw_csv)
    with (output_dir / "audit_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    conflicts.to_csv(output_dir / "static_conflicts.csv", index=False)
    static_columns = schema.static_columns(frame)
    template = frame.groupby(schema.id_column, sort=True)[static_columns].first().reset_index()
    if not conflicts.empty:
        for _, conflict in conflicts.iterrows():
            template.loc[
                template[schema.id_column] == conflict[schema.id_column], conflict["column"]
            ] = np.nan
    template.to_csv(output_dir / "static_override_template.csv", index=False)
    return report


def make_design_groups(static: pd.DataFrame, schema: DataSchema) -> pd.Series:
    signature_columns = schema.composition_columns(static) + list(schema.process_columns)
    missing = [c for c in signature_columns if c not in static.columns]
    if missing:
        raise DataQualityError(f"Cannot build design signature; missing: {missing}")
    rounded = static[signature_columns].copy()
    for column in signature_columns:
        rounded[column] = pd.to_numeric(rounded[column], errors="raise").round(
            schema.signature_decimals
        )
    hashes = pd.util.hash_pandas_object(rounded, index=False).astype("uint64")
    unique_hashes = {value: index for index, value in enumerate(pd.unique(hashes), start=1)}
    return hashes.map(lambda value: f"G{unique_hashes[value]:03d}")


def _validate_override(
    override: pd.DataFrame,
    ids: pd.Series,
    schema: DataSchema,
    static_columns: list[str],
) -> pd.DataFrame:
    if schema.id_column not in override.columns:
        raise DataQualityError(f"Static override lacks {schema.id_column}")
    if override[schema.id_column].duplicated().any():
        raise DataQualityError("Static override must contain one row per ID")
    absent_ids = sorted(set(ids.unique()).difference(override[schema.id_column].unique()), key=str)
    if absent_ids:
        raise DataQualityError(f"Static override is missing IDs: {absent_ids}")
    absent_columns = sorted(set(static_columns).difference(override.columns))
    if absent_columns:
        raise DataQualityError(f"Static override is missing columns: {absent_columns}")
    return override[[schema.id_column, *static_columns]].copy()


def freeze_dataset(
    raw_csv: str | Path,
    output_dir: str | Path,
    schema: DataSchema,
    static_override_csv: str | Path | None = None,
) -> dict:
    """Create immutable modelling tables; never guesses conflicting static values."""
    raw_csv = Path(raw_csv)
    output_dir = Path(output_dir)
    frame = read_csv(raw_csv)
    report, conflicts = audit_dataframe(frame, schema)
    if report["duplicate_id_temperature_rows"]:
        raise DataQualityError("Duplicate ID-temperature rows must be resolved before freezing")

    static_columns = schema.static_columns(frame)
    if static_override_csv is None:
        if not conflicts.empty:
            raise DataQualityError(
                f"Found {len(conflicts)} ID/column static conflicts. "
                "Provide an author-verified --static-override table."
            )
        static = frame[[schema.id_column, *static_columns]].drop_duplicates().copy()
    else:
        override = read_csv(static_override_csv)
        static = _validate_override(override, frame[schema.id_column], schema, static_columns)

    static["design_group"] = make_design_groups(static, schema).to_numpy()
    long = frame[[schema.id_column, schema.temperature_column, schema.target_column]].copy()
    long = long.merge(
        static[[schema.id_column, "design_group"]], on=schema.id_column, how="left", validate="many_to_one"
    )
    modelling = long.merge(static, on=[schema.id_column, "design_group"], how="left", validate="many_to_one")

    if modelling.isna().any().any():
        bad = modelling.columns[modelling.isna().any()].tolist()
        raise DataQualityError(f"Frozen modelling table contains missing values: {bad}")

    output_dir.mkdir(parents=True, exist_ok=True)
    static.to_csv(output_dir / "alloy_static_master.csv", index=False)
    long.to_csv(output_dir / "ys_long.csv", index=False)
    modelling.to_csv(output_dir / "modeling_table.csv", index=False)

    dictionary = []
    for column in modelling.columns:
        if column == schema.target_column:
            role, source, deployable = "target", "experiment", True
        elif column == schema.temperature_column:
            role, source, deployable = "condition", "experiment/design", True
        elif column == "design_group" or column == schema.id_column:
            role, source, deployable = "identifier", "dataset", True
        elif column.startswith(schema.composition_prefix):
            role, source, deployable = "composition", "experiment/literature", True
        elif column in schema.process_columns:
            role, source, deployable = "process", "experiment/literature", True
        elif column == "PAGS":
            role, source, deployable = "microstructure", "experiment", False
        elif any(column.startswith(prefix) for prefix in schema.phase_prefixes) or column.startswith(
            ("T1_PROP_", "T2_PROP_", "T1_SYS_", "T2_SYS_")
        ) or column in {
            "A3_Temperature_C", "Ms_C", "M50_C", "M90_C", "dT=Normal-A3"
        }:
            role, source, deployable = "physics", "CALPHAD", True
        else:
            role, source, deployable = "feature", "unknown", False
        dictionary.append(
            {"column": column, "dtype": str(modelling[column].dtype), "role": role, "source": source, "deployable": deployable}
        )
    pd.DataFrame(dictionary).to_csv(output_dir / "data_dictionary.csv", index=False)

    metadata = {
        "source": str(raw_csv.resolve()),
        "source_sha256": sha256_file(raw_csv),
        "static_override": str(Path(static_override_csv).resolve()) if static_override_csv else None,
        "rows": int(len(modelling)),
        "ids": int(static[schema.id_column].nunique()),
        "design_groups": int(static["design_group"].nunique()),
    }
    with (output_dir / "freeze_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    return metadata
