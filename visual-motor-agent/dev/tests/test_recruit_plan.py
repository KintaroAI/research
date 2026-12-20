import numpy as np
import pytest

import recruit_plan as P


@pytest.mark.parametrize("seed", [1, 2])
def test_visit_order_and_last_frame(seed):
    order = P.visits(seed, False)
    assert order[:120] == P.visits(seed, True)
    assert order[120:125] == (seed-1, 2-seed, 2, seed-1, 2-seed)
    assert [order.count(i) for i in range(3)] == [77, 77, 16]
    starts = np.array([P.INTRO-32, P.INTRO-31, P.INTRO, P.INTRO+2000-31])
    assert P.labels(starts, seed, False).tolist() == [2-seed, 2, 2, seed-1]


def test_hunger_only_forces_fresh_and_breaks_tie_by_index():
    policy = P.Hunger()
    raw = np.array([0, 1, 2, 0, 2, 2, 2, 2], np.int8)
    for i in range(700):
        got, action = policy.choose(raw)
        assert action == int(i >= 500)
        assert got[0] == (0 if i < 500 else (1 if i < 600 else 2))
        np.testing.assert_array_equal(got[1:], raw[1:])
    assert policy.choose(raw)[1] == 0


def test_immediate_stop_and_no_second_burst_for_same_path():
    p = P.Hunger()
    p.idle = [0, 300, 500]
    assert p.choose(np.full(8, 2, np.int8))[1] == 2
    assert p.choose(np.zeros(8, np.int8))[1] == 0
    p.idle = [0, 600, 603]
    assert p.choose(np.zeros(8, np.int8))[0][0] == 2
    assert p.choose(np.full(8, 2, np.int8))[1] == 2
    assert p.choose(np.zeros(8, np.int8))[0][0] == 1
