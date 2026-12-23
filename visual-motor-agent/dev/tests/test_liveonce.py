import numpy as np
import pytest

import liveonce as V


@pytest.mark.parametrize("arm", V.ARMS)
def test_immediate_write_and_final_tick(arm):
    rng = np.random.default_rng(392)
    scores = rng.random((2999, 5, 2), dtype=np.float32)
    route = V.Router(arm)
    winners, writers = V.decisions(arm, scores, 16, 48000)
    observed = []
    for i, s in enumerate(scores):
        assert route.observe(s) == winners[i]
        observed.extend([route.write() for _ in range(16)])
    np.testing.assert_array_equal(observed[:47969], writers)
    assert writers[-1] == winners[-1] and (writers < 5).sum() == 2999
    assert (writers[:469] < 5).sum() == 30


def test_identical_winner_still_gets_update():
    route = V.Router("Quarter")
    for _ in range(4):
        route.observe(np.ones((5, 2), np.float32))
        assert [route.write() for _ in range(16)] == [0]+[5]*15
