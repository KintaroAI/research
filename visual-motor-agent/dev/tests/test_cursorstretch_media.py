"""Task 00447. Full-length replays, block accounting and comparisons on matched starts."""
import base64
from copy import deepcopy
import zlib

import numpy as np
import pytest

import cursorstretch_media as media


def unroll(encoded, kind, columns):
    a = np.frombuffer(zlib.decompress(base64.b64decode(encoded)), dtype=kind)
    return a.reshape(columns, -1).T


@pytest.mark.parametrize("teacher", [False, True])
def test_every_displayed_command_retains_its_board_and_unrounded_readings(teacher):
    # The third turn follows a hit. Include a tie and a different raw proposal.
    rows = [dict(goal=g, turn=t, result=r, pulse=p, m=np.linspace(.123456781238, .82, 5)+i/100)
            for i, (g, t, r, p) in enumerate(((88000, 1, "Tie", 0),
                                              (88000, 2, "Clicked", 1),
                                              (88001, 1, "Collision", 2)))]
    data = dict(before=np.array([[1, 1, 2], [1, 1, 2], [1, 3, 0]], np.uint8),
                after=np.array([[1, 1, 2], [1, 3, 0], [1, 3, 0]], np.uint8),
                actions=np.array(list("?CL"), "S1"), proposed=np.array(list("?CR"), "S1"),
                familiarity=np.arange(15).reshape(3, 5)/3., errors=np.arange(9, dtype=np.float32).reshape(3, 3)/7)
    if teacher:
        data["teacher_loss"] = data["errors"][:, :2]
    else:
        for r in rows:
            del r["pulse"]
    stream = media.packed(rows, data)
    tags = unroll(stream["tags"], "u1", 11)
    np.testing.assert_array_equal(tags[:, :3], data["before"])
    np.testing.assert_array_equal(tags[:, 3:6], data["after"])
    assert tags[:, 6].tobytes() == b"?CL" and tags[:, 7].tobytes() == b"?CR"
    assert tags[:, 8].tolist() == [1, 2, 1]
    assert [media.EVENTS[e] for e in tags[:, 9]] == [r["result"] for r in rows]
    assert tags[:, 10].tolist() == ([0, 1, 2] if teacher else [0]*3)
    assert unroll(stream["goals"], "<u4", 1).ravel().tolist() == [88000, 88000, 88001]
    np.testing.assert_array_equal(unroll(stream["levels"], "<f8", 5), [r["m"] for r in rows])
    np.testing.assert_array_equal(unroll(stream["visits"], "<f8", 5), data["familiarity"])
    np.testing.assert_array_equal(unroll(stream["errors"], "<f4", 3 if teacher else 1),
                                  data["errors"][:, [2, 0, 1] if teacher else [2]])


def life():
    def interval(start, n):
        return dict(start=start+1, end=start+n, hits=n//10, goals=n//5, timeouts=n//10,
                    collisions=n//500, wrong_click=0, overrides=n//100)
    return dict(all=interval(0, media.END),
                blocks=[interval(t, 100000) for t in range(0, media.END, 100000)],
                intervals=[interval(t, 10000) for t in range(0, media.END, 10000)])


def test_block_totals_must_match_their_own_ten_adjacent_windows():
    data = life()
    media.validate_blocks(data)
    data["intervals"][9]["hits"] -= 1
    data["intervals"][10]["hits"] += 1
    with pytest.raises(ValueError, match="live results"):
        media.validate_blocks(data)
    data = life()
    data["blocks"][2]["start"] -= 1
    with pytest.raises(ValueError, match="play block"):
        media.validate_blocks(data)


def test_distinct_clocks_expose_preset_checks_and_the_correct_parent():
    summary, parent, teachers = dict(number=432, arms={}), dict(number=431, arms={}), {}
    for name in reversed(media.ARMS):
        practice = {str(t): dict(held=dict(second=145 if t >= 150000 else 142)) for t in media.DEMOS}
        scores = {str(t): dict(held=dict(second=1 if t else 145)) for t in media.PLAY}
        arm = summary["arms"][name] = dict(live=life(), practice=practice, scores=scores,
                                           acquisition=dict(first_144=150000))
        parent["arms"][name] = dict(practice=deepcopy(practice), scores=deepcopy(scores),
                                    live=life(), acquisition=dict(first_144=None))
        if name != "Control":
            teachers[name] = {str(t): {"empty": 1} for t in media.READOUT}
            arm["readout"] = deepcopy(teachers[name])
    d = media.comparison(summary, teachers, parent)
    assert list(d["arms"]) == list(media.ARMS)
    assert d["prior"]["Control"]["first"] is None
    summary["arms"]["Mean"]["readout"].pop("450000")
    with pytest.raises(ValueError, match="teacher"):
        media.comparison(summary, teachers, parent)
    parent["arms"]["Control"]["practice"]["100000"]["held"]["second"] = 180
    with pytest.raises(ValueError, match="baseline"):
        media.comparison(summary, teachers, parent)


def test_video_selects_first_changed_two_target_result_in_either_direction():
    data = {name: {t: dict(empty=[dict(h=[3, 0]) for _ in range(180)]) for t in (0, media.END)}
            for name in media.ARMS}
    assert media.changed(data) == 0
    data["Ramp"][media.END]["empty"][0]["h"] = [0, 0]
    data["Reward"][media.END]["empty"][5]["h"][1] = 9
    assert media.changed(data) == 5
    data["Mean"][0]["empty"][2]["h"][1] = 11
    assert media.changed(data) == 2


def test_viewer_exposes_all_five_blocks_and_checkpoint_roles():
    html = media.template()
    assert html.count("__DATA__") == 1 and "<!-- " not in html
    assert html.count('max="500000"') == 2 and 'max="100000"' not in html
    assert "VM 00432" in html and "All 100k" not in html and "at 100k," not in html
    for identifier in ("role", "metric", "curve", "map", "periods", "streams", "time", "readout", "tests"):
        assert html.count(f'id="{identifier}"') == 1
    assert 'name+" before and after"' in html and 'name+" and its teacher"' in html
    assert 'd.arms.Control.live.intervals.length' in html and "a.live.blocks.map" in html
