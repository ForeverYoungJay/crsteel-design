from __future__ import annotations

import pandas as pd

from crsteel.screening import apply_physics_constraints, generate_candidates


def test_candidate_generation_balances_composition(tmp_path):
    cfg = {
        "samples": 8,
        "seed": 1,
        "balance_element": "wFe",
        "bounds": {"wC": [0.1, 0.2], "wCr": [8.0, 10.0]},
        "discrete": {"Normal": [1000, 1050], "Temper1": [750], "Temper2": [0]},
    }
    frame = generate_candidates(cfg, tmp_path / "candidates.csv")
    assert len(frame) == 8
    assert ((frame[["wFe", "wC", "wCr"]].sum(axis=1) - 100).abs() < 1e-10).all()


def test_physics_constraints_report_reasons():
    frame = pd.DataFrame(
        {
            "Normal": [1050, 850],
            "A3_Temperature_C": [850, 840],
            "Ms_C": [300, 500],
            "T2_VPV_M23C6": [0.02, 0.1],
        }
    )
    accepted, rejected = apply_physics_constraints(
        frame,
        {
            "a3_margin_min_c": 30,
            "ms_range_c": [150, 400],
            "phase_bounds": {"T2_VPV_M23C6": [0, 0.08]},
        },
    )
    assert len(accepted) == 1
    assert "Ms_out_of_range" in rejected.iloc[0]["physics_rejection_reason"]

