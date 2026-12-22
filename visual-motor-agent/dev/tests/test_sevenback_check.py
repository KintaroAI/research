"""Task 00379. Prior tails, optimizer retention, paired readings and byte residuals."""
import numpy as np
import pytest

import sevenback_check as C


def test_every_direction_twice_and_all_visit_probes():
    order, widths, labels = C.schedule()
    assert len(labels) == 48000 and len(C.TICKS) == 130
    v = np.r_[6, order]
    for a in range(7):
        for b in range(7):
            assert ((v[:-1] == a) & (v[1:] == b)).sum() == 2*int(a != b)
    assert max(widths[order == 6]) == 1994


def test_incoming_seven_updates_confirm_a_previous_block_only():
    w = np.full(7, 4, np.uint8)
    logs, rates, p = C.timeline(w, 1, (0, 6, 7))
    assert not rates.any() and not logs["cold"].any()
    assert p[6]["slow"][4] == 4992 and p[7]["slow"][4] == 5024
    assert p[7]["live"][4] == 5056


def test_short_cold_run_does_not_displace_a_writer():
    w = np.r_[np.full(63, 1, np.uint8), np.uint8(4)]
    logs, rates, p = C.timeline(w, 1, (0, 63, 64))
    assert logs["cold"].nonzero()[0].tolist() == [0]
    assert p[63]["visible"].tolist() == [1] and p[63]["resident"].tolist() == [4]
    assert rates.sum() == 63 and p[64]["live"][4] == 4993


def test_retention_changes_only_after_confirmation():
    w = np.r_[np.full(64, 2, np.uint8), np.full(64, 4, np.uint8)]
    one, one_rates, x = C.timeline(w, 1, (0, 64, 128))
    keep, kept_rates, y = C.timeline(w, 5, (0, 64, 128))
    assert np.flatnonzero(one["evicted"] != 5).tolist() == [63, 127]
    assert (keep["evicted"] == 5).all()
    assert x[128]["slow"][4] == 32 and y[128]["slow"][4] == 5024
    assert y[128]["resident"].tolist() == [2, 4]
    assert one_rates.all() and kept_rates.sum() == 64


def test_delta_is_modulo_256_from_its_own_anchor():
    base = np.array([1, 255, 137], np.uint8)
    fields = dict(delta=np.array([255, 12, 217], np.uint8), sample=None, base=np.asarray("alpha"))
    np.testing.assert_array_equal(C.unpack(fields, "beta", "alpha", base), [0, 11, 98])
    with pytest.raises(ValueError):
        C.unpack(fields, "beta", "wrong", base)


def test_late_and_early_failures_separated():
    report = dict(rows={"500":dict(passed=False), "24000":dict(passed=True)},
                  permanent={"500":dict(passed=True), "24000":dict(passed=True)}, safe=True, access=True)
    passed = C.decision(report)
    assert passed["advance"] and passed["early"] == [500]
    report["permanent"]["24000"]["passed"] = False
    assert not C.decision(report)["advance"]
