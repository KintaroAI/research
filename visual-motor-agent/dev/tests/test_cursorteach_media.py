"""Task 00444. Viewer penalties and selection of illustrated games."""
import numpy as np
import pytest

import cursorteach_media as media


@pytest.mark.parametrize("arm", media.ARMS[1:])
def test_discount_restores_on_fifth_update_unless_renewed(arm):
    rows = [dict(result=r) for r in ("Missed click", "Clicked", "Moved", "On target", "Clicked",
                                     "Missed click", "Collision", "Board edge", "Moved")]
    phase = [0, 1, 2, 3, 1, 2, 3, 4, 0] if arm == "Reward" else [0]*len(rows)
    loss = np.arange(18, dtype=np.float32).reshape(9, 2)/100
    weights = np.array([.1 if p else 1. for p in phase], np.float32)
    assert media.attach(rows, arm, weights, loss) == sum(bool(p) for p in phase)
    assert [r["pulse"] for r in rows] == phase
    assert [r["mse"] for r in rows] == loss.tolist()
    weights[1] = 1. if arm == "Reward" else .1
    with pytest.raises(ValueError, match="click history"):
        media.attach(rows, arm, weights, loss)


def test_video_compares_moving_teachers_at_same_live_decision():
    live = {name: [dict(a="U", pulse=0) for i in range(18)] for name in media.ARMS}
    live["Reward"][3]["pulse"] = 1
    live["Control"][1]["a"] = "R"
    assert list(media.windows(live)) == [(1, 9, 3)]
    live["Slow"][12]["a"] = "L"
    assert list(media.windows(live)) == [(1, 9, 3), (11, 15, 12)]
    live["Slow"][7]["a"] = "C"
    assert list(media.windows(live)) == [(1, 9, 3)]


@pytest.mark.parametrize("kind", ["block", "empty"])
def test_examples_use_detours_or_second_click_in_held_out_games(kind):
    wins = [7] if kind == "block" else [5, 9]
    fail = [0] if kind == "block" else [5, 0]
    frozen = {name: {media.END: {kind: [dict(h=fail) for _ in range(360)]}} for name in media.ARMS}
    rows = frozen["Frozen"][media.END][kind]
    if kind == "block":
        rows[71]["h"] = wins
        rows[216]["h"] = wins
    else:
        rows[0]["h"] = [0, 0]
        rows[180]["h"] = wins
    assert media.example(frozen, kind)[0] == 0
    rows[80 if kind == "block" else 8]["h"] = wins
    pos, games = media.example(frozen, kind)
    assert pos == 8 and [g["h"] for g in games] == [fail, wins, fail, fail]


def test_teacher_counts_hold_two_clicks_and_pair_both_three_turn_games():
    hits = {0: 3, 1: 3, 2: 3, 3: 4, 72: 6, 215: 5, 216: 5}
    blocked = [dict(h=[hits.get(i, 0)]) for i in range(360)]
    empty = [dict(h=[3, 8 if i in (0, 180) else 0]) for i in range(181)]
    assert media.teacher_counts(blocked, empty) == dict(empty=1, obstacles=7, detours=2, pairs=1)


def test_viewer_compares_all_students_without_changing_learning_rate():
    s = media.template()
    assert s.count("__DATA__") == 1 and "<!-- " not in s and "VM 00429" in s
    assert "Trace" not in s and "Dip" not in s and "Boost" not in s
    assert 'compare("Control","Reward")' in s and '["Frozen","Slow"]' in s and '["Slow","Reward"]' in s
    assert "Next renewal" in s and "Next full penalty" in s and "0.000003" in s
    assert s.count('class="cluster pickers"') == 2
    for key in ("liveNav", "testNav", "matched", "streams", "tests", "exposure",
                "disagreement", "gaps", "periods", "readout"):
        assert s.count('id="'+key+'"') == 1


def test_display_new_control_and_exclude_archived_results():
    d = dict(number=429, arms={name: {} for name in ("Constant", "Control", "Frozen", "Slow", "Reward")})
    assert tuple(media.students(d)["arms"]) == ("Control", "Frozen", "Slow", "Reward")
    assert media.PAIR == ("Control", "Reward")
    assert "Constant" not in media.template() and "4090" not in media.template()
    del d["arms"]["Control"]
    with pytest.raises(ValueError, match="Unexpected study"):
        media.students(d)
