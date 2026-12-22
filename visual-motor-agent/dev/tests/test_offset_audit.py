"""Task 00350. Check retention against small streams with known change times."""
import numpy as np
import pytest

import offset_audit as A


@pytest.mark.parametrize("method,expected", [
    ("Standard", [0, 0, 0, 0, 32]),
    ("Half", [0, 16, 16, 32, 48]),
    ("Offset8", [0, 8, 8, 8, 40]),
    ("Offset16", [0, 16, 16, 16, 48]),
])
def test_promote_only_old_enough_snapshots(method, expected):
    for n, count in zip([31, 32, 47, 63, 64], expected, strict=True):
        observed = A.kept(np.zeros(n, np.uint8), method)
        np.testing.assert_array_equal(observed, np.arange(n) < count)


def test_switches_and_skips_reset_the_block_and_no_final_flush():
    w = np.repeat([0, 1, 3, 1, 0], [32, 31, 1, 31, 46])
    expected = np.zeros_like(w, bool)
    expected[:8] = True
    expected[95:103] = True
    np.testing.assert_array_equal(A.kept(w, "Offset8"), expected)
    with pytest.raises(ValueError, match="writer"):
        A.kept(np.array([4]), "Standard")


def test_nineteen_mixed_updates_at_end_of_a_960_step_run():
    writes = np.repeat([3, 1], [31, 960])
    labels = np.repeat([2, 3], [972, 19])
    for method in A.METHODS:
        row = A.analyze(writes, labels, method)
        assert row["committed"] == row["pure"]+row["mixed"]
        assert row["applied"] == 960
        expected = [973, 974, 975] if method in ("Half", "Offset16") else []
        assert row["mixed_ticks"] == expected


def test_short_visit_counts_follow_update_ticks_even_when_promoted_later():
    labels = np.repeat([0, 1], 96)
    writes = np.full(192, 3, np.uint8)
    writes[65:97] = 0  # Matures on the first mixed frame of the second visit.
    writes[128:159] = 1
    row = A.analyze(writes, labels, "Offset8")
    assert row["short_totals"] == [8, 0]
    assert row["mixed"] == 0 and row["short_visits"] == 1
    assert row["short_pure"] == row["committed"] == 8


def test_carried_history_is_distinct_from_an_empty_opening():
    labels = np.zeros(64, np.uint8)
    writes = np.zeros_like(labels)
    with pytest.raises(ValueError, match="opening"):
        A.analyze(writes, labels, "Standard")
    row = A.analyze(writes, labels, "Standard", prior=3)
    assert row["mixed_ticks"] == list(range(1, 32))
    assert row["pure"] == 1
