import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import evaudit_metrics as m


def test_empty_empty_assignment_cost_is_zero():
    assert m.local_bipartite_cost(np.zeros((0, 0)), unmatched_penalty=1.1) == 0.0


def test_one_side_empty_assignment_cost_is_unmatched_penalty():
    assert m.local_bipartite_cost(np.zeros((0, 3)), unmatched_penalty=1.1) == 1.1
    assert m.local_bipartite_cost(np.zeros((4, 0)), unmatched_penalty=1.1) == 1.1


def test_unmatched_penalty_must_exceed_cap():
    try:
        m.local_bipartite_cost(np.eye(2), unmatched_penalty=1.0, cap=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("unmatched_penalty <= cap should be rejected")


def test_assignment_prefers_real_low_cost_matches():
    C = np.array([[0.05, 0.90], [0.90, 0.07]])
    got = m.local_bipartite_cost(C, unmatched_penalty=1.10)
    assert abs(got - 0.06) < 1e-12
