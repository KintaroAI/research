"""Task 00364. Test unequal exposures, provenance at seams and interrupted restarts."""
import numpy as np

import uneven_check as U


def test_balanced_unequal_lengths_and_directed_boundaries():
    order, lengths, labels = U.timeline()
    assert order[0] == 4 and order[-1] == 5
    np.testing.assert_array_equal(labels, np.repeat(order, lengths))
    for j in range(6):
        assert tuple(sorted(lengths[order == j])) == U.DURATIONS
        assert np.count_nonzero(labels == j) == 8000
        outgoing = order[np.r_[5, order[:-1]] == j]
        np.testing.assert_array_equal(np.sort(outgoing), np.repeat(np.delete(np.arange(6), j), 2))


def test_cold_attempts_distinguish_interruption_and_censoring():
    writes = np.repeat(np.array([0, 4, 0, 4, 2], np.uint8), [63, 1, 64, 7, 15])
    events, _ = U.R.timeline(writes, [0], 3, 442, [1, 3], np.array([110, 384]), 442)
    failed, pending = U.activations(writes, events)
    np.testing.assert_array_equal(np.flatnonzero(failed), [0])
    np.testing.assert_array_equal(np.flatnonzero(pending), [135])
    assert events["evicted"][127] == 1


def test_credit_follows_source_even_when_promotion_occurs_in_next_world():
    # Last mixed observation excluded from the first correct block.
    labels = np.repeat(np.array([4, 0], np.uint8), [64, 96])
    prior = np.full(31, 4, np.uint8)
    writes = np.repeat(np.array([4, 0, 4], np.uint8), [31, 64, 65])
    raw = np.where(writes == 0, 1, 255).astype(np.uint8)
    events, _ = U.R.timeline(writes, [0], 4, 0, [1, 3], np.array([64, 64]), 0)
    coverage = U.coverage(prior, writes, raw, labels, events)
    assert coverage["visits"][0]["pure"]["correct_committed"] == 32
    assert coverage["visits"][1]["mixed"]["evictions"] == 1
    assert coverage["mixed"]["writes"] == 31 and coverage["mixed"]["committed"] == 0
    assert coverage["by_length"]["64"] == dict(visits=1, without_correct=0, correct=32, mixed=0)


def test_mixed_target_windows_are_not_counted_as_correct():
    labels = np.repeat(np.array([4, 2], np.uint8), [64, 96])
    prior = np.full(31, 4, np.uint8)
    writes = np.repeat(np.array([0, 4], np.uint8), [64, 96])
    keys = np.full_like(writes, 1)
    events, _ = U.R.timeline(writes, [0], 4, 0, [1, 3], np.array([64, 64]), 0)
    coverage = U.coverage(prior, writes, keys, labels, events)
    assert coverage["mixed"]["committed"] == 31
    assert coverage["coverage"]["Breakout"]["correct_committed"] == 1
    assert coverage["by_length"]["96"]["without_correct"] == 1
