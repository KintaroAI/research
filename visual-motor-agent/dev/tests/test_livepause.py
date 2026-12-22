"""Count the skipped ticks from the handoff, including the handoff itself."""
import numpy as np
import pytest
import livepause as P


def run(arm, winners):
    costs = np.ones((len(winners),5,2), np.float32)
    costs[np.arange(len(winners)), winners] = .02
    selected, writes = P.decisions(arm, costs, 16, 31+16*len(winners))
    r = P.Router(arm)
    live = []
    for expected, evidence in zip(selected, costs, strict=True):
        assert r.observe(evidence) == expected
        live.extend(r.write() for _ in range(16))
    np.testing.assert_array_equal(live, writes)
    return live


@pytest.mark.parametrize("arm", P.ARMS)
def test_first_choice_not_handoff(arm):
    assert run(arm, [3, 3]) == [3]*32


@pytest.mark.parametrize("arm", P.ARMS)
def test_include_change_and_restart(arm):
    assert run(arm, [0, 3, 3, 3]) == [0]*16 + [5]*31 + [3]*17
    assert run(arm, [4, 2, 1, 1]) == [4]*16 + [5]*47 + [1]


def test_actual_length():
    scores = np.ones((2999, 5, 2), np.float32)
    scores[-1, 3] = .1
    w, updates = P.decisions("Quarter", scores, 16, 48000)
    assert len(updates) == 47969 and updates[-1] == 5 and w[-1] == 3
