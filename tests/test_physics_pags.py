from __future__ import annotations

import numpy as np
import pandas as pd

from crsteel.data import DataSchema
from crsteel.pags import PAGSSurrogate
from crsteel.physics import derive_thermodynamic_descriptors


def test_thermodynamic_sum_difference_and_weighted_stats():
    frame = pd.DataFrame(
        {
            "T1_VPV_FCC": [0.90],
            "T1_VPV_M23C6": [0.06],
            "T1_VPV_VN": [0.04],
            "T2_VPV_BCC_FE": [0.80],
            "T2_VPV_M23C6": [0.15],
            "T2_VPV_VN": [0.05],
            "T1_PROP_G__M23C6": [100.0],
            "T1_PROP_G__VN": [200.0],
            "T2_PROP_G__M23C6": [80.0],
            "T2_PROP_G__VN": [220.0],
            "T1_SYS_U": [1000.0],
            "T2_SYS_U": [800.0],
        }
    )
    result = derive_thermodynamic_descriptors(frame)
    np.testing.assert_allclose(result.loc[0, "THERMO_DELTA_VPV_M23C6"], 0.09)
    np.testing.assert_allclose(result.loc[0, "THERMO_SUM_VPV_VN"], 0.09)
    np.testing.assert_allclose(result.loc[0, "THERMO_T1_SECONDARY_FRACTION"], 0.10)
    np.testing.assert_allclose(result.loc[0, "THERMO_T1_G_SECONDARY_WMEAN"], 140.0)
    np.testing.assert_allclose(result.loc[0, "THERMO_DELTA_SYS_U"], -200.0)


def test_pags_surrogate_crossfit_and_uncertainty():
    rows = []
    for index in range(8):
        for temperature in [25.0, 600.0]:
            rows.append(
                {
                    "design_group": f"G{index}",
                    "ID": index,
                    "TTTemp": temperature,
                    "wFe": 90 - 0.1 * index,
                    "wC": 0.08 + 0.01 * index,
                    "wCr": 9 + 0.1 * index,
                    "Normal": 1000 + 5 * index,
                    "Temper1": 750,
                    "Temper2": 0,
                    "PAGS": 8 + 0.4 * index,
                }
            )
    frame = pd.DataFrame(rows)
    surrogate = PAGSSurrogate(DataSchema(), n_estimators=20, random_state=1)
    mean, std = surrogate.cross_fitted_predictions(frame, n_splits=4)
    assert mean.shape == (len(frame),)
    assert (std > 0).all()
    surrogate.fit(frame)
    prediction, uncertainty = surrogate.predict(frame.iloc[:3], return_std=True)
    assert prediction.shape == uncertainty.shape == (3,)
