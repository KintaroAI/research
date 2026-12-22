"""Task 00350. Distinguish active, confirmed and erased offset updates."""
import numpy as np
import pytest

import offset_check as C


@pytest.mark.parametrize("n,kept,pending", [(1, 0, None), (7, 0, None), (8, 0, 8), (31, 0, 8),
                                             (32, 8, None), (39, 8, None), (40, 8, 40), (63, 8, 40),
                                             (64, 40, None), (72, 40, 72), (96, 72, None)])
def test_staggered_snapshot_and_promotion(n, kept, pending):
    record = C.ledger(np.zeros(n, np.uint8))
    assert record["pending"] == pending and record["confirmed"][0] == (kept or None)
    assert C.H.counts(record["status"]) == dict(committed=kept, discarded=0, live=n-kept)


def test_skip_interrupt_and_next_slot_do_not_inherit_provisional_values():
    writes = np.repeat([1, 3, 1, 2, 3], [31, 1, 35, 63, 1]).astype(np.uint8)
    result = C.ledger(writes)
    np.testing.assert_array_equal(result["tick"], [8, 40, 75, 107])
    assert result["confirmed"] == [None, 40, 75]
    assert result["pending"] is None
    assert C.H.counts(result["status"]) == dict(committed=16, discarded=113, live=0)


def test_first_pending_clock_and_clear_on_confirmation(tmp_path):
    path = tmp_path/"pending.npz"
    value, moments = np.ones(2, np.float32), np.ones((2, 2), np.float32)
    def check(n, step):
        hashes = {n: C.H.digest(value, moments, step)}
        state = C.ledger(np.zeros(n, np.uint8))
        np.savez(path, active=np.int64(0), run=np.int64(n), step=np.int64(step), values=value, moments=moments)
        C.pending_state(path, state, [100, 0, 0], hashes, 2)
    check(8, 108)
    check(40, 132)
    for n, step in ((8, 132), (40, 108), (32, 0)):
        with pytest.raises((ValueError, AssertionError)):
            check(n, step)


def test_raw_key_switch_forces_new_wait_on_shared_slot():
    raw = np.array([255]*62+[0]*10+[1]*32, np.uint8)
    fresh = np.zeros(len(raw), bool)
    fresh[62] = True
    held = np.zeros(len(raw), bool)
    held[31:62] = True
    mapping = np.array([[0, 0, 1, 2]], np.uint8)
    writes = C.assignments(dict(chosen=raw, requests=fresh, held=held, mapping=mapping))
    np.testing.assert_array_equal(np.flatnonzero(writes < 3), np.r_[62:72, 103])


def test_short_visit_final_and_by_end_depend_on_promotion_time():
    labels = np.repeat([3, 2], 96)
    writes = np.full(len(labels), 3, np.uint8)
    writes[72:104] = 0
    rows, lengths = C.visits(labels, writes)
    assert rows[0]["by_end"] == 0 and rows[0]["delayed"] == 8
    assert rows[1]["mixed"]["discarded"] == 8
    assert lengths["96"]["zero"] == 1 and lengths["96"]["zero_by_end"] == 2


def test_safety_and_relative_score_guardrails_are_separate():
    def table(d):
        return {str(t): {"Key": {"pct": dict(D=d, E=86., joint=71., Discs=50., poison=53.)}}
                for t in range(24000, 48001, 4000)}
    lengths = {"96": dict(visits=12, zero=2, mixed=0)}
    assert C.compare(table(84.), table(85.), lengths, True)["advance"]
    assert not C.compare(table(83.99), table(85.), lengths, True)["advance"]
    assert not C.compare(table(90.), table(85.), lengths, False)["advance"]
    lengths["96"]["mixed"] = 1
    assert not C.compare(table(90.), table(85.), lengths, True)["advance"]
