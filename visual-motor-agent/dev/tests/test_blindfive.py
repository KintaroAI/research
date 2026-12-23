import numpy as np
import pytest
import blindfive as B


@pytest.mark.parametrize("arm", B.ARMS)
def test_random_schedule(arm):
    scores = np.random.default_rng(394).random((2999, 5, 2), dtype=np.float32)
    expected, updates = B.decisions(arm, scores, 16, 48000)
    for data in (scores, 1.-scores):
        policy = B.Router(arm)
        selected = np.asarray([policy.observe(x) for x in data])
        np.testing.assert_array_equal(selected, expected)
    assert len(updates) == 47969 and set(updates.tolist()) == set(range(5))
    assert updates[-1] == selected[-1]


def test_paired_draws():
    costs = np.zeros((2999, 5, 2), np.float32)
    x, y = (B.decisions(arm, costs, 16, 48000)[0] for arm in B.ARMS)
    np.testing.assert_array_equal(x[::16], y[::16])
    assert all(len(set(y[i:i+16])) == 1 for i in range(0, len(y), 16))
