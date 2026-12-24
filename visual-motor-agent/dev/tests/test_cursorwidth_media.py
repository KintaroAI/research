"""Tiny synthetic cases for width qualification and deterministic illustrations."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursorwidth_media as media


def sample():
    arms = {}
    for a in media.ARMS:
        width = int(a[1:])
        rows = {str(t): dict(held=dict(hit=180 if width >= 48 else 0, n=180))
                for t in media.TICKS}
        arms[a] = media.checks.summarize(width, media.TICKS, rows)
    return dict(arms=arms)


def test_first_crossing_and_later_loss_respect_exact_threshold():
    d = sample()
    rows = d["arms"]["W24"]["scores"]
    for t, hit in [(6000, 144), (12000, 145), (25000, 143), (100000, 144)]:
        rows[str(t)]["held"]["hit"] = hit
    d["arms"]["W24"] = media.checks.summarize(24, media.TICKS, rows)
    assert media.first_drop(d, "W24") == 25000
    assert media.first_drop(d, "W48") is None
    assert media.first_drop(d, "W12") is None
    assert media.smallest(d, "strong") == "W24"
    assert media.smallest(d, "sustained") == "W48"


def test_smallest_width_even_if_success_is_not_monotonic():
    d = sample()
    assert media.comparison(d) == ("W48", "W24")
    d["arms"]["W12"]["strong"] = True
    assert media.comparison(d) == ("W12", "W4")
    d["arms"]["W4"]["strong"] = True
    assert media.comparison(d) == ("W192", "W4")
    for r in d["arms"].values():
        r["strong"] = False
    assert media.smallest(d, "strong") is None
    assert media.comparison(d) == ("W192", "W4")


def test_video_uses_held_first_success_in_both_directions():
    one, both, miss = (dict(hit=v) for v in ([6, 0], [6, 10], [0, 0]))
    d = sample()
    rows = {"W48": {100000: [one, miss, both, both]}, "W24": {100000: [both, one, miss, miss]}}
    assert media.shots(d, rows)[-3:] == [(100000, 0, None), (100000, 1, "W24"), (100000, 2, "W48")]
    rows["W48"][100000] = [miss]*180+[one]
    rows["W24"][100000] = [one, one]+[miss]*179
    assert [v for v in media.shots(d, rows) if v[0] == 100000] == [(100000, 0, "W24")]


def test_aligned_and_familiar_metrics_use_correct_group_sizes():
    d = sample()
    d["arms"]["W4"]["scores"]["100000"].update(click=dict(n=36, hit=18), seen=dict(n=180, hit=9))
    assert media.percent(d, "W4", 100000, group="click") == 50
    assert media.percent(d, "W4", 100000, group="seen") == 5
    assert media.percent(d, "W4", 100000) == 0
