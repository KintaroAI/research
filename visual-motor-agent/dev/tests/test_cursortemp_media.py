"""Check causal display of the raw, adjusted and sampled decisions."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursortemp_media as media


def trace():
    # A rightward collision, then greedy Down but sampled Up, a hit and a new target.
    levels = np.asarray([[0, 0, 0, 1, 0], [.8, .81, 0, .9, 0], [0, 0, 0, 0, 1], [0, 0, 1, 0, 0]],
                        np.float32)
    visits = np.zeros((4, 5))
    visits[1, 3] = 1+2**-.25
    boards = np.array([[7, 1, 8], [7, 1, 8], [1, 1, 8], [1, 9, 2], [0, 9, 2]], np.uint8)
    return dict(squares=np.broadcast_to(levels[:, None, :, None, None], (4, 4, 5, 8, 8)),
                familiarity=visits, temperature=np.array([.01, .03, .02, .01]),
                proposed=np.array(list("RRCL"), "S1"), greedy=np.array(list("RDCL"), "S1"),
                actions=np.array(list("RUCL"), "S1"), before=boards[:-1], after=boards[1:],
                uniform=np.random.default_rng(44101).random(4), errors=np.zeros((4, 3)),
                reset=[True, False, False, False], repeated=[True, False, False, False])


def test_two_separate_changes_and_target_reset():
    rows = media.sampled_rows(trace(), "Adaptive")
    assert [r["result"] for r in rows] == ["Collision", "On target", "Clicked", "Moved"]
    assert [(r["t"], r["turn"]) for r in rows] == [(1, 1), (3, 2), (2, 3), (1, 1)]
    second = rows[1]
    assert (second["p"], second["g"], second["a"]) == ("R", "D", "U")
    p = media.odds(second)
    assert 0 < second["u"] < p[0] < p[1] and p[3] < .001 and sum(p) == pytest.approx(1.)
    assert list(media.windows(rows)) == [(0, 3, 1)]


@pytest.mark.parametrize("key,value", [("uniform", .75), ("temperature", .01), ("greedy", b"U"),
                                       ("proposed", b"D"), ("actions", b"D"), ("repeated", True)])
def test_reject_wrong_replay(key, value):
    data = trace()
    data[key][1] = value
    with pytest.raises((ValueError, AssertionError)):
        media.sampled_rows(data, "Adaptive")


def test_fixed_temperatures_and_greedy():
    data = trace()
    for name, level in (("Low", 3), ("Medium", 5)):
        data["temperature"][:] = level/100
        assert [r["t"] for r in media.sampled_rows(data, name)] == [level]*4
    assert media.odds(dict(a="C", t=0)).tolist() == [0., 0., 0., 0., 1.]
    assert media.odds(dict(a="?", t=0)).tolist() == [0.]*5
    np.testing.assert_allclose(media.probabilities(np.full(5, .5), .01), .2)


def test_no_requirement_for_a_changed_draw_after_collision():
    rows = media.sampled_rows(trace(), "Adaptive")
    rows[1]["g"] = "U"
    assert list(media.windows(rows)) == []
    rows[-1]["g"] = "R"
    assert list(media.windows(rows)) == [(3, 4, 3)]


def test_detours_use_only_the_two_selected_models():
    frozen = {a: {media.END: dict(block=[dict(h=[0]) for _ in range(360)])} for a in media.ARMS}
    a, b, c, d = [r[media.END]["block"] for r in frozen.values()]
    b[72]["h"], c[78]["h"], d[216]["h"] = [9], [3], [7]
    assert media.examples(frozen) == [0]
    a[77]["h"], d[91]["h"], a[92]["h"] = [8], [6], [8]
    assert media.examples(frozen) == [5, 19]


def test_template_shows_timing_sampling_and_frozen_controls():
    src = media.template()
    assert src.count("__DATA__") == 1 and "<!-- " not in src
    assert src.count('class="cluster pickers"') == 2
    assert "VM 00426" in src and "VM 00425" not in src
    assert "Greedy ≠ played" in src and "Next different draw" in src
    for k in ("liveNav", "testNav", "matched", "commands", "checks", "motion", "segments", "changes"):
        assert src.count(f'id="{k}"') == 1
