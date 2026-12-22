"""Task 00367. Compare to the nearest unusual key but free the shared slot."""
import numpy as np

import motiongate_check as M


def bank():
    return dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
                counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 0, 64, 64]], np.int64),
                mapping=np.array([[0, 0, 1, 2]], np.uint8), chosen=np.full(31, 3, np.uint8))


def test_first_failed_then_exact_tie_releases_the_low_pair():
    samples = np.eye(6)[[4, 5]*16+[5]*33]
    result, tests = M.route(samples, np.ones(65, bool), bank(), (0, 32, 63, 64, 65))
    assert [t["last"] for t in tests] == [32, 64]
    assert tests[0]["rejected"] and np.isclose(tests[0]["agreement"], np.sqrt(.5))
    assert not tests[1]["rejected"] and tests[1]["agreement"] == tests[1]["required"] == 1
    assert tests[1]["parent"] == 1 and M.C.release(result) == 64
    assert result["requests"].sum() == 64 and result["held"].sum() == 63
    np.testing.assert_array_equal(result["counts"][-1], [128, 2, 64, 64])
    np.testing.assert_array_equal(result["mapping"][-1], [3, 0, 1, 2])
    np.testing.assert_array_equal(result["writes"], [3]*63+[0, 0])
    np.testing.assert_array_equal(result["sums"][-1, 1], 2*samples[-1])


def test_partial_block_clears_on_rescued_admission():
    x = np.eye(6)[[4]*31+[0]+[5]*31]
    x[31] = [0, 0, .6, 0, -.8, 0]
    result, tests = M.route(x, np.ones(len(x), bool), bank(), (0, len(x)))
    assert tests == [] and result["rescued"][31] and result["chosen"][31] == 2
    assert (result["agreement"] == -1).all() and (result["required"] == -1).all()
    assert M.evidence(result, tests)["cede"] is None


def test_nearest_high_key_is_chosen_on_final_request():
    b = bank()
    b["sums"][0, 3] *= .625
    samples = np.eye(6)[[4]*31+[5]]
    samples[-1] = [0, 0, 0, .2, 0, np.sqrt(.96)]
    result, tests = M.route(samples, np.ones(32, bool), b, (0, 32))
    assert tests[0]["parent"] == 2 and tests[0]["required"] == .625
    assert result["writes"][-1] == 0
    np.testing.assert_array_equal(result["sums"][-1, 3], b["sums"][0, 3])


def test_repeated_weak_blocks_do_not_poison_any_key():
    x = np.eye(6)[[4, 5]*51]
    result, tests = M.route(x, np.ones(len(x), bool), bank(), (0, len(x)))
    assert M.evidence(result, tests)["rejected"] == 3 and result["held"].all()
    assert not result["cede"].any() and not (result["writes"] < 3).any()
    for k in M.FIELDS:
        np.testing.assert_array_equal(result[k][0], result[k][-1], strict=True)
