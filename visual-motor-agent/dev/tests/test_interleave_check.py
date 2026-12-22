"""Task 00348. Validate timing, delayed commitments and conditional scores."""
import numpy as np
import pytest

import interleave_check as C


def test_matched_schedule_and_balanced_squares():
    streams = C.schedules()
    fixed, normal = streams["Fixed"]
    order, durations = streams["Shuffled"]
    alternate, widths = streams["Jitter"]
    np.testing.assert_array_equal(fixed, np.tile(np.arange(4), (12, 1)))
    np.testing.assert_array_equal(order, alternate)
    np.testing.assert_array_equal(durations, normal)
    assert (normal == 1000).all()
    np.testing.assert_array_equal(order[0], [3, 2, 1, 0])
    np.testing.assert_array_equal(widths[0], [2000, 96, 504, 1400])
    for k in range(0, 12, 4):
        ids = np.repeat(order[k:k+4].ravel(), widths[k:k+4].ravel())
        np.testing.assert_array_equal(np.bincount(ids), [4000]*4)


def test_promoted_tail_counted_by_source_window_after_switch():
    labels = np.repeat([0, 1], 96)
    # 63 pure A writes, then 1 mixed. Only the first 32 get promoted.
    raw = np.full(192, 255, np.uint8)
    raw[33:97] = 0
    writes = np.full(192, 3, np.uint8)
    writes[33:97] = 0
    identity = dict(A=dict(keys=[0], slots=[0]), Discs=dict(keys=[1], slots=[0]))
    visits, by_length = C.visits(labels, raw, writes, identity)
    assert visits[0]["by_end"] == 0 and visits[0]["delayed"] == 32
    assert visits[1]["mixed"]["discarded"] == 1
    assert by_length["96"]["zero"] == 1 and by_length["96"]["zero_by_end"] == 2


def test_wrong_key_and_wrong_slot_distinct_from_mixed():
    labels = np.repeat([3, 0], 100)
    raw = np.zeros(200, np.uint8)
    writes = np.zeros(200, np.uint8)
    writes[:31] = 3
    raw[:31] = 255
    identity = dict(E=dict(keys=[1], slots=[1]), A=dict(keys=[2], slots=[0]))
    visits, lengths = C.visits(labels, raw, writes, identity)
    assert visits[0]["wrong_slot"] == 69
    assert visits[1]["wrong_slot"] == 0 and visits[1]["wrong_key"] == 28
    assert lengths["100"]["mixed"] == 31 and lengths["100"]["pure"] == 97


def test_disagreement_uses_actual_histories_not_whole_rule_means():
    truth = {"A": np.zeros((3, 16), np.uint8)}
    key = np.array([0, 1, 1], np.uint8)
    slots = [{"A": (np.array([0., 1., 0.]), np.zeros((3, 16), np.uint8))},
             {"A": (np.array([0., 0., 1.]), np.ones((3, 16), np.uint8))}]
    result = C.partition(slots, key, truth, "A")
    assert result["disagree"] == 1
    assert result["different"]["n"] == 16
    assert result["different"]["Auto"]["A"]["pct"] == 100
    assert result["different"]["Key"]["A"]["pct"] == 0
    assert result["same"]["Key"]["A"]["pct"] == 50


def test_motion_denominator_and_missing_subset():
    key = np.zeros(2, np.uint8)
    scores = [{"Discs": (np.arange(2), np.array([[2, 1], [1, 0]]))}]
    result = C.partition(scores, key, {}, "Discs")
    assert result["different"]["Auto"]["poison"]["pct"] is None
    assert result["same"]["n"] == 4
    assert result["same"]["Key"]["Discs"]["pct"] == 75
    assert result["same"]["Key"]["poison"]["pct"] == 25


def test_unobserved_warmup_is_neither_pure_nor_mixed_for_e_opening():
    ticks = C.SAVES[:8]
    labels = np.tile(np.repeat([3, 2, 1, 0], 1000), 4)
    initial = dict(sums=np.zeros((1, 4, 4), np.float32), counts=np.zeros((1, 4), np.int64),
                   high=np.zeros((1, 4), np.int64), mapping=np.full(4, 255, np.uint8))
    r, writes = C.L.route(np.eye(4)[labels[31:]], labels[31:] >= 2, initial, ticks, "Empty")
    C.L.lookup(r, dict.fromkeys(C.R.WORLDS, np.eye(4)))
    states = dict.fromkeys(ticks, (np.zeros((3, 2)), None, np.zeros(3, int)))
    for d in (29.99, 30):
        rows = {str(t): {"Key": {"pct": dict(A=70, joint=25, D=d, E=30, Discs=40)}} for t in ticks}
        report = C.summarize(rows, states, r, writes, labels, ticks)
        assert report["proceed"] == (d == 30) and not report["advance"]
        assert report["coverage"]["E"]["total"] == 4*969
        assert report["coverage"]["mixed"]["total"] == 15*31
        assert report["wrong_key"] == report["wrong_slot"] == report["refusals"] == 0
        assert report["all_worlds"]


def test_screen_and_overall_robustness_are_distinct():
    reports = {a: dict(proceed=False, advance=False) for a in C.ARMS}
    assert not C.decision(reports, 16000)["proceed"]
    with pytest.raises((ValueError, AssertionError)):
        C.decision(reports, 48000)
    reports["Fixed"] = dict(proceed=True, advance=True)
    assert C.decision(reports, 48000)["proceed"] and not C.decision(reports, 48000)["advance"]
