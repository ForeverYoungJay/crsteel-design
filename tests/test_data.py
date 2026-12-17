from __future__ import annotations

import pandas as pd
import pytest

from crsteel.data import DataQualityError, DataSchema, audit_dataframe, freeze_dataset


def sample_frame() -> pd.DataFrame:
    rows = []
    for identifier, carbon, ys0 in [(1, 0.10, 500), (2, 0.12, 550), (3, 0.12, 555)]:
        for temperature, drop in [(25.0, 0), (600.0, 200)]:
            rows.append(
                {
                    "ID": identifier,
                    "TTTemp": temperature,
                    "YS": ys0 - drop,
                    "Normal": 1050,
                    "Temper1": 780,
                    "Temper2": 0,
                    "A3_Temperature_C": 850 + identifier,
                    "Ms_C": 300 + identifier,
                    "T1_VPV_FCC": 1.0,
                    "T2_VPV_FCC": 0.0,
                    "T2_VPV_BCC_FE": 1.0,
                    "PAGS": 10.0,
                    "wFe": 100 - carbon - 9,
                    "wC": carbon,
                    "wCr": 9.0,
                }
            )
    return pd.DataFrame(rows)


def test_audit_detects_static_conflict():
    frame = sample_frame()
    frame.loc[(frame.ID == 1) & (frame.TTTemp == 600), "Ms_C"] = 999
    report, conflicts = audit_dataframe(frame, DataSchema())
    assert report["static_conflict_count"] == 1
    assert conflicts.iloc[0]["column"] == "Ms_C"


def test_freeze_groups_identical_designs(tmp_path):
    frame = sample_frame()
    raw = tmp_path / "raw.csv"
    frame.to_csv(raw, index=False)
    metadata = freeze_dataset(raw, tmp_path / "processed", DataSchema())
    static = pd.read_csv(tmp_path / "processed" / "alloy_static_master.csv")
    assert metadata["design_groups"] == 2
    assert static.loc[static.ID == 2, "design_group"].item() == static.loc[static.ID == 3, "design_group"].item()


def test_freeze_blocks_conflicts(tmp_path):
    frame = sample_frame()
    frame.loc[(frame.ID == 1) & (frame.TTTemp == 600), "wC"] = 0.3
    raw = tmp_path / "raw.csv"
    frame.to_csv(raw, index=False)
    with pytest.raises(DataQualityError):
        freeze_dataset(raw, tmp_path / "processed", DataSchema())

