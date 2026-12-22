"""Task 00352. Distinguish isolated winners, compatible assignments and fixed-base reads."""
import numpy as np
import pytest

import relative_check as R


def state():
    return dict(sums=np.eye(5, dtype=np.float32)[None, :4]*64,
                counts=np.full((1, 4), 64, np.int64),
                high=np.array([[0, 0, 64, 64]], np.int64),
                mapping=np.array([[0, 0, 1, 2]], np.uint8), chosen=np.full(31, 3, np.uint8))


def test_relative_tie_floor_and_required_rivals():
    scores = np.array([[.25, .5], [.26, .5], [.1, .499], [.7, .7], [-np.inf, .6]])
    np.testing.assert_array_equal(R.contest(scores), [True, False, False, False, False])
    assert not R.contest(np.array([.9]))


@pytest.mark.parametrize("low,score,flag,target,rescued", [
    (.25, .5, True, 2, True),
    (.26, .5, True, 255, False),
    (.03, .49, True, 255, False),
    (.70, .5, True, 255, False),
    (.20, .7, False, 255, False),
    (.52, .7, False, 0, False),
    (.10, .98, True, 2, False),
])
def test_intraclass_exception_includes_familiar_rivals(low, score, flag, target, rescued):
    old = state()
    x = np.array([low, 0, score, 0, np.sqrt(1-low*low-score*score)])
    key, _, bound, changed = R.admit(x, flag, *(old[k][0] for k in ("sums", "counts", "high")), 3)
    assert key == target and changed == rescued
    assert bound == (.95 if flag else .5)


def test_rescue_preserves_run_and_delays_release():
    x = np.zeros((64, 5))
    x[:, -1] = 1
    x[31] = [0, 0, .6, 0, -.8]
    r = R.route(x, np.ones(64, bool), state(), 2, "Cede", (0, 32, 64))
    assert R.C.release(r) == 64 and r["held"].sum() == 62
    np.testing.assert_array_equal(np.flatnonzero(r["rescued"]), [31])
    assert r["chosen"][31] == 2 and r["writes"][31] == 3 and r["writes"][63] == 0
    assert r["threshold"][31] > r["similarity"][31] >= .5


def test_read_comparison_on_one_set_of_centers():
    old = state()
    queries = np.array([[.25, 0, .5, 0, 0], [.26, 0, .5, 0, 0], [0, .1, .96, 0, 0]])
    R.lookup(old, dict.fromkeys(R.WORLDS, queries))
    for w in R.WORLDS:
        np.testing.assert_array_equal(old["original_"+w+"_route"], [[0, 0, 1]])
        np.testing.assert_array_equal(old[w+"_route"], [[1, 0, 1]])
