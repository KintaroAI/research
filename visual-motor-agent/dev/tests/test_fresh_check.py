"""Task 00347. Check fresh starts, allocation constraints, updates and scoring."""
import numpy as np
import pytest

import fresh_check as C


def initial():
    return dict(sums=np.eye(4, dtype=np.float32)[None], counts=np.ones((1, 4), np.int64),
                high=np.array([[0, 1, 0, 1]], np.int64), mapping=C.K.MAPPING.copy())


def run(ids, flags, arm="Empty"):
    return C.route(np.eye(4)[ids], np.asarray(flags, bool), initial(), (0, len(ids)+31), arm)


def test_no_preceding_context_and_first_update_on_pending_confirmation():
    for arm, j in (("Loaded", 2), ("Empty", 0)):
        r, writes = run([0]*33, [0]*33, arm)
        assert (writes[:62] == 3).all() and (writes[62:] == j).all()
        assert (r["chosen"][:31] == 255).all() and (r["similarity"][:31] == -1).all()
        if arm == "Empty":
            assert r["requests"].sum() == 32 and r["held"].sum() == 31
            assert r["counts"][-1, 0] == 2 and r["chosen"][61] == 255
        else:
            assert not r["requests"].any() and r["counts"][-1, 0] == 34


def test_class_change_restarts_confirmation_and_uses_current_key_only():
    flags = [0]*31+[1]*32+[0]*32+[0]*32+[1]*32
    ids = [2]*31+[1]*32+[0]*32+[2]*32+[3]*32
    record, writes = run(ids, flags)
    np.testing.assert_array_equal(np.flatnonzero(writes < 3)+1, [94, 126, 158, 190])
    np.testing.assert_array_equal(record["mapping"][-1], [0, 1, 1, 2])
    np.testing.assert_array_equal(record["counts"][-1], [1]*4)
    np.testing.assert_array_equal(record["high"][-1], [1, 0, 0, 1])
    np.testing.assert_array_equal(record["sums"][-1], np.eye(4)[[1, 0, 2, 3]])


def test_no_capacity_for_a_third_high_but_another_low_can_still_share():
    mapping = np.array([0, 1, 2, 255])
    counts, high = np.array([1, 1, 1, 0]), np.array([1, 0, 1, 0])
    assert C.free(mapping, counts, high, True) is None
    assert C.free(mapping, counts, high, False) == (3, 1)
    mapping[3] = 1
    assert C.free(mapping, counts, high, False) is None


def test_key_switch_resets_wait_even_when_slots_match():
    r, writes = run([0]*33+[2]*32, [0]*65, "Loaded")
    np.testing.assert_array_equal(np.flatnonzero(writes < 3)+1, [63, 64, 96])
    np.testing.assert_array_equal(writes[writes < 3], [2]*3)
    assert not r["requests"].any()


def test_empty_probe_falls_back_to_base_with_no_key_match():
    r, writes = run([0]*50, [0]*50)
    C.lookup(r, dict.fromkeys(C.Y.WORLDS, np.eye(4)))
    assert (r["raw_D_route"][0] == 255).all() and not r["D_route"][0].any()
    counts = C.allocation(r, np.zeros(len(writes), int), writes)
    assert counts["retrieval"]["A"]["correct_key"] == [0, 4]
    assert counts["retrieval"]["A"]["correct_slot"] == [0, 4]
    assert counts["allocated"] == [63, -1, -1, -1]


def test_first_31_incomplete_windows_excluded_from_mixed_counts():
    ticks = C.R.SAVES[:6]
    labels = np.repeat([0, 1, 2, 3, 0, 1], 1000)
    r, writes = C.route(np.eye(4)[labels[31:]], labels[31:] >= 2, initial(), ticks, "Empty")
    C.lookup(r, dict.fromkeys(C.Y.WORLDS, np.eye(4)))
    states = dict.fromkeys(ticks, (np.zeros((3, 2)), None, np.zeros(3, int)))
    for d in (29.99, 30):
        rows = {str(t): {"Key": {"pct": dict(A=70, joint=25, D=d, E=30, Discs=40)}} for t in ticks}
        report = C.summarize(rows, states, r, writes, labels, ticks)
        assert report["proceed"] == (d == 30) and not report["advance"]
        assert report["coverage"]["mixed"]["total"] == 5*31
        assert report["held"] == 124 and report["refusals"] == 0
        assert report["skipped"] == report["paused"]+report["held"]+31
        assert report["all_worlds"]


def test_gate_only_needs_one_screen_pass_and_reports_empty_success_separately():
    reports = dict(Loaded=dict(proceed=True, advance=True), Empty=dict(proceed=False, advance=False))
    decision = C.decision(reports, 48000)
    assert decision["proceed"] and not decision["advance"]
    reports["Loaded"]["proceed"] = False
    with pytest.raises((ValueError, AssertionError)):
        C.decision(reports, 48000)
