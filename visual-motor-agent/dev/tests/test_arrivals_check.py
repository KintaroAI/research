"""Task 00376. Separate late or absent arrivals from erroneous allocations."""
import numpy as np

import arrivals_check as A


def sample(n=96):
    old = dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
               counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 0, 64, 64]], np.int64),
               mapping=np.array([[0, 0, 1, 2]], np.uint8), chosen=np.full(31, 3, np.uint8))
    images = np.arange(31+n, dtype=np.uint8)[:, None, None]//4
    return images, np.eye(6)[4+np.arange(n)%2], np.ones(n, bool), old, (0, n)


def test_order_resets_only_the_prefix_and_advances_the_rng():
    x = A.orders()
    assert x.shape == (16, 4096) and x.dtype == np.int64
    np.testing.assert_array_equal(x[::2].ravel(), np.arange(10096, 42864))
    for i in range(0, 16, 2):
        np.testing.assert_array_equal(np.sort(x[i+1]), x[i])
        assert (np.diff(x[i+1].reshape(-1, 8), axis=1) == 1).all()
    assert len(np.unique(x[1::2] % 4096, axis=0)) == 8


def test_relaxed_changes_only_motion_and_still_requires_adjacent_passes():
    args = sample()
    original, _ = A.T.route(*args)
    record, tests = A.relaxed(*args)
    assert A.C.release(original) is None
    assert record["armed"][31] and A.C.release(record) == 64
    assert tests[0]["near"] == 1 and tests[0]["far"] == 2
    assert tests[1]["armed_before"] and not tests[1]["strict"]
    args[2][36] = False
    assert A.C.release(A.relaxed(*args)[0]) is None


def test_unchanged_strict_bypass_even_when_both_changes_zero():
    args = sample()
    args[0][:] = 0
    args[1][:] = args[1][0]
    record, tests = A.relaxed(*args)
    assert A.C.release(record) == 32 and tests[0]["strict"] and not tests[0]["smooth"]


def test_purity_of_releasing_block_can_differ_from_purity_of_both_blocks():
    args = sample()
    record, tests = A.relaxed(*args)
    previous = np.full(128, 3, np.uint8)
    row = A.summarize(args[0], np.arange(96), np.zeros((96, 2)), args[2], previous, record, tests)
    assert row["release_pure"] and not row["evidence_pure"]


def test_late_censored_mixed_and_false_releases_are_not_successes():
    def event(tick):
        return dict(cede=tick, release_pure=tick is not None and tick >= 63)
    strict = []
    for tick in (None, 100, 500, 501, 4096, 62, 64, 95):
        strict.extend((event(tick), event(None)))
    loose = strict.copy()
    loose[3] = event(200)
    result = A.verdict(dict(Strict=strict, Relaxed=loose))
    stats = result["totals"]["Strict"]
    assert stats["within100"] == 3 and stats["within500"] == stats["pairs"] == 4
    assert stats["censored"] == 1 and stats["false"] == 0
    assert result["extra_false"] == [1] and result["keep_strict"]
    assert not result["advance"] and result["totals"]["Relaxed"]["pairs"] == 3
