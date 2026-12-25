"""Small CPU checks for the replay of the doubled student."""
import numpy as np
import pytest

import cursorgrow_media as media


def test_click_immediately_after_growth():
    teach = [[18, 0, 0, 1], [12, 0, 0, 0], [6, 0, 0, 0], [0, 0, 3, 0]]
    blocks = [[2, 2]]*3+[[2, 1]]
    noise = np.full((4, 4, 8, 8), 225, np.uint8)
    rows = media.demonstration(teach, blocks, noise)
    assert [r["tick"] for r in rows] == [499999, 500000, 500001, 500002]
    assert [r["command"] for r in rows] == list("UUUC")
    assert rows[1]["after"] == rows[2]["before"] == [6, 0, 2]
    assert rows[-1]["after"] == [0, 3, 1]
    assert (rows[-1]["image"][4:12, 48:56] == 225).all()
    teach[2][-1] = 1
    with pytest.raises(ValueError, match="Broken"):
        media.demonstration(teach, blocks, noise)


def test_pairs_require_both_exactly_in_three_and_empty_needs_second_target():
    layouts = media.world.trials().tolist()
    blocked = [dict(h=[0], b=[s]) for s in layouts]
    for i, turns in enumerate((3, 4, 3, 3)):
        blocked[i]["h"][0] = turns
    v = next(i for i in range(72, 216) if layouts[i][0] % 6 == layouts[i][1] % 6)
    blocked[v]["h"][0] = 7
    ordinary = [dict(h=[5, 0]), dict(h=[6, 11])]
    values = media.flags(dict(block=blocked, empty=ordinary))
    assert values["empty"].tolist() == [False, True]
    assert values["pairs"].sum() == 1 and values["pairs"][1]
    assert values["vertical"].sum() == 1 and not values["horizontal"].any()
    assert values["block"].sum() == 5


def test_same_win_count_can_hide_both_gains_and_losses():
    before = {"block": np.array([True, False, True])}
    after = {"block": np.array([False, True, True])}
    media.paired(before, after, {"block": dict(gained=1, lost=1)})
    with pytest.raises(ValueError, match="matched"):
        media.paired(before, after, {"block": dict(gained=0, lost=0)})


def test_first_minimum_and_first_later_recovery():
    data = {t: dict(empty=180) for t in media.TICKS}
    assert media.dip(data) == (None, None)
    for t in media.TICKS[1:]:
        data[t]["empty"] = 175
    assert media.dip(data) == (500500, None)
    data[550000]["empty"] = 180
    data[600000]["empty"] = 180
    assert media.dip(data) == (500500, 550000)


def test_targets_use_both_late_rows_and_are_independent():
    data = {500000: dict(block=48), 950000: dict(empty=171, block=65, axial=12),
            1000000: dict(empty=171, block=66, axial=12)}
    assert [r["met"] for r in media.criteria(data)] == [True, False, True]
    data[1000000].update(empty=170, axial=11)
    data[950000].update(block=66)
    assert [r["met"] for r in media.criteria(data)] == [False, True, False]
