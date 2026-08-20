import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import evaudit_metrics as m


def test_threshold_search_enforces_utility_floors():
    res = m.split_conformal_threshold_search(
        np.zeros((6, 3)),
        np.array([10.0, 3.0, 1.0]),
        tau=1.0,
        delta=0.1,
        eff_sem_by_lambda=np.array([0.2, 0.9, 0.9]),
        eff_spat_by_lambda=np.array([0.8, 0.4, 0.6]),
        near_empty_by_lambda=np.array([0.0, 0.0, 0.01]),
        exact_empty_by_lambda=np.array([0.0, 0.0, 0.0]),
        min_eff_sem=0.85,
        min_eff_spat=0.5,
        max_near_empty=0.1,
        max_exact_empty=0.05,
    )
    assert res["selected"] == 2


def test_spatial_failure_target_definition():
    costs = np.array([[0.1, 0.6, 0.4], [0.8, 0.2, 0.51]])
    H = m.spatial_failure_targets(costs, rho_spat=0.5)
    assert H.tolist() == [[False, True, False], [True, False, True]]
