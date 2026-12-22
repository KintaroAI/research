"""Task 00353. Balance, input overlap, retained updates and dual reading criteria."""
import numpy as np

import circuit_check as C


def test_circuit_includes_inherited_breakout_change():
    order = C.order()
    np.testing.assert_array_equal(order[:10], [1, 2, 4, 0, 1, 3, 0, 1, 2, 4])
    assert order[-1] == 4
    np.testing.assert_array_equal(np.bincount(order), np.full(5, 12))
    visits = np.r_[4, order]
    counts = np.bincount(visits[:-1]*5+visits[1:], minlength=25).reshape(5, 5)
    np.testing.assert_array_equal(counts, (1-np.eye(5, dtype=int))*3)


def test_history_overlap_requires_byte_match_and_reports_future_match_separately():
    movie = np.arange(128, dtype=np.uint8)[:, None, None]
    cases = np.stack([movie[31:63], movie[65:97], movie[70:102]])
    cases[1, 24] += 1
    cases[2, 23] += 1
    result = C.duplicates(movie, [("court", cases)])
    assert result == {"court": [dict(row=0, start=1, end=32, full=True),
                                dict(row=1, start=35, end=66, full=False)]}


def test_repeated_query_removed_from_key_auto_opening_copy_and_each_forced_slot():
    n = 4
    keep = np.array([False, True, True, True])
    flags = np.zeros((n, 2, 3), bool)
    flags[:, :, 0] = True
    flags[:, 0, 1] = True
    flags[0, :, 1] = True
    flags[3, 0, 0:2] = False
    slots = [dict(Breakout=(np.full(n, j), flags)) for j in range(4)]
    results = C.reduced(slots, dict(Breakout=np.arange(n)), keep, flags, flags)
    assert set(results) == {"Key", "Auto", "Copy", "Opening", "First", "Second", "Third", "Fourth"}
    for r in results.values():
        assert r["ball"] == dict(n=2, hits=2, misses=0)
        assert r["paddle"] == dict(n=3, hits=0, misses=0)


def test_mixed_promotions_and_wrong_pure_writes_are_distinct():
    before = np.zeros(54, np.uint8)
    labels = np.repeat(np.array([1, 2], np.uint8), 800)
    raw = np.repeat(np.array([0, 2], np.uint8), 800)
    writes = np.full(len(raw), 3, np.uint8)
    writes[:10] = 0
    raw[:10] = 1
    writes[831:] = 1
    writes[840] = 0
    raw[840] = 1
    record = dict(writes=writes, chosen=raw, rescued=np.zeros(len(raw), bool))
    z = C.transition_summary(before, record, labels)
    assert z["visits"][0]["lag"] == 10 and z["visits"][1]["lag"] == 0
    assert z["coverage"]["Discs"]["writes"] == 0 and z["coverage"]["Discs"]["accepted"] == 769
    assert z["directions"]["Breakout"]["Discs"]["mixed"]["writes"] == 10
    assert z["inherited_tail"]["committed"] == 32 and z["mixed"]["committed"] == 0
    assert z["pure"]["wrong_write"] == 1 and z["pure"]["wrong_committed"] == 0
    assert z["coverage"]["D"]["committed"] == 704


def test_non_target_world_cannot_train_frozen_option():
    labels = np.zeros(800, np.uint8)
    record = dict(writes=np.zeros(800, np.uint8), chosen=np.ones(800, np.uint8),
                  rescued=np.zeros(800, bool))
    z = C.transition_summary(np.array([3], np.uint8), record, labels)
    assert z["mixed"]["committed"] == 31 and z["pure"]["wrong_committed"] == 737
    assert z["coverage"]["A"]["wrong_write"] == 769 and z["visits"][0]["lag"] is None


def test_screen_and_late_ball_requirement_are_separate():
    def point(paddle, ball):
        return dict(paddle=dict(n=100, hits=paddle), ball=dict(n=100, hits=ball))
    grades = {}
    for t in (6000, *range(24000, 48001, 4000)):
        grade = dict(Key=point(45 if t == 6000 else 70, 3), Copy=point(20, 1), Opening=point(0, 2))
        C.grade(grade, dict(joint=60, D=80, E=80, Discs=45))
        grades[str(t)] = grade
    result = C.decision(grades)
    assert result["proceed"] and result["advance"] and not result["full"]
    assert len(result["ball_failed"]) == 7 and not result["failed"]
