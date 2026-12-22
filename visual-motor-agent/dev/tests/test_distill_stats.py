"""Task 00346. Check the pre-handoff statistics and paired synthetic draws."""
import numpy as np
import pytest

import distill_stats as D


def test_only_input_planes_from_applied_survivor_updates_count():
    written = np.array([2, 0, 2, 3, 1, 3, 2], np.uint8)
    clips = np.full((len(written)+28, 64, 4, 4), np.nan, np.float32)
    accepted = np.array([2, 6])
    indices = accepted[:, None]+4*np.arange(6)
    rng = np.random.default_rng(346)
    unique = np.unique(indices)
    clips[unique] = rng.normal(size=(len(unique), 64, 4, 4))
    stats, rms = D.summarize(clips, written, 1)
    # Overlapping input planes occur once per actual use, including
    # the first window's first target as the second window's last input.
    z = clips[indices].astype(np.float64)
    assert set(stats) == {"mean", "std", "count"}
    assert stats["count"] == 12 and stats["count"].dtype == np.int64
    for k, ref in (("mean", z.mean((0, 1))), ("std", z.std((0, 1)))):
        # The online and batch reductions can straddle a float32 midpoint.
        assert stats[k].dtype == np.float32
        np.testing.assert_array_max_ulp(stats[k], ref.astype(np.float32), maxulp=1)
    assert rms == pytest.approx(np.sqrt(np.square(np.diff(z, axis=1)).mean()))


def test_constant_histories_have_zero_variance_and_missing_histories_fail():
    clips = np.ones((29, 64, 4, 4), np.float32)
    stats, rms = D.summarize(clips, np.array([2]), 0)
    assert rms == 0 and not stats["std"].any()
    with pytest.raises(ValueError, match="histories"):
        D.summarize(clips, np.array([3]), 0)
    clips[20] = np.nan
    with pytest.raises(ValueError, match="histories"):
        D.summarize(clips, np.array([2]), 0)


def test_draws_are_reproducible_independently_of_call_order():
    expected = np.random.default_rng([346, 8]).standard_normal((1, 6, 64, 4, 4), dtype=np.float32)
    np.testing.assert_array_equal(D.noise(8), expected, strict=True)
    assert not np.array_equal(D.noise(9), expected)
    np.testing.assert_array_equal(D.noise(np.int64(8)), expected, strict=True)
    with pytest.raises(ValueError, match="index"):
        D.noise(-1)
