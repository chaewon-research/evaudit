import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaudit_metrics as m

def test_nan_mask_rejection():
    with pytest.raises(ValueError):
        m.spatial_efficiency(np.array([[1.0, np.nan]]))

def test_empty_mask_accounting():
    mask = np.array([[0,0,0,0],[1,0,0,0]], dtype=bool)
    sem = np.array([True, True])
    assert m.exact_empty_mask_rate(mask, sem, conditional_on_semantic=True) == 0.5
    assert m.near_empty_mask_rate(mask, sem, gamma=0.10, conditional_on_semantic=True) == 0.5

def test_ratio_of_sums_nan_handling():
    mask = np.array([[0,0],[1,1]], dtype=bool)
    fail = np.array([[1,1],[1,0]], dtype=bool)
    assert m.selected_failure_ratio_of_sums(mask, fail) == 0.5
    vals = m.selected_failure_rate(mask, fail)
    assert np.isnan(vals[0]) and vals[1] == 0.5

def test_symmetric_assignment_cost():
    C = np.array([[0.1, 0.9],[0.8,0.2]])
    assert m.local_bipartite_cost(C, unmatched_penalty=1.1) == pytest.approx(0.15)
    assert m.local_bipartite_cost(np.zeros((0, 0)), unmatched_penalty=1.1) == pytest.approx(0.0)
