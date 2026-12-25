import numpy as np
import pytest

from cursormean_timing import phases


def test_overlapping_windows_and_weighted_cost():
    hits = np.array([False, True, True, False, False, False, False, True])
    errors = np.column_stack([np.arange(1, 9), np.ones(8)])
    coeff = np.array([1, .1, .1, .1, .1, .1, 1, .1])
    values = phases(hits, errors, coeff)
    assert [values[k]["count"] for k in ("hit", "following", "outside")] == [3, 3, 2]
    assert values["hit"]["weighted_sum"] == pytest.approx(.1*(3+4+9))
    assert values["following"]["disagreement"] == 6
    assert values["actual"] == pytest.approx((2+8+.1*(3+4+5+6+7+9))/8)
    assert values["uniform"] == pytest.approx(5.5*.571546)


def test_constant_has_no_reweighting_effect():
    values = phases(np.zeros(5, bool), np.ones((5, 2)), np.full(5, .571546, np.float32))
    assert values["hit"]["disagreement"] is None
    assert values["actual"] == values["uniform"]
