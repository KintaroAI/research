"""Task 00173. Known changes in each quarter, including a comparison decided by one save."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clip_eval as C
import long_clip_tables as T


def test_long_follow_needs_the_final_exit(tmp_path):
    assert C.LONG_STEPS == tuple(range(10000, 240001, 10000))
    run = tmp_path / "Four_s1"
    run.mkdir()
    (run / "metrics.jsonl").write_text('{"step":240000}\n')
    assert C.latest_closed(run, 240000) == 239999
    run.with_suffix(".status").write_text("0\n")
    assert C.latest_closed(run, 240000) == 240000
    assert C.latest_closed(run) == 60000


def test_quarter_boundaries_and_seed_pairing():
    four = np.repeat([.1, .6, .4, .5], 6)[None, None, :] * np.ones((4, 2, 1))
    eight = np.full_like(four, .55)
    eight[-1] = 0.
    values = dict(Four=four, Eight=eight)
    q = T.comparisons(values)
    assert q["Eight minus Four, Q4"]["verdict"] == "ahead"
    assert q["Eight Q4 minus Q1"]["verdict"] == "unresolved"
    np.testing.assert_allclose(q["Four Q4 minus Q1"]["delta"], .4)
    np.testing.assert_allclose(q["Four Q4 minus Q3"]["delta"], .1)
    eight[1, 1, -6:] = .50
    assert T.comparisons(values)["Eight minus Four, Q4"]["verdict"] == "unresolved"
    with pytest.raises(ValueError):
        T.comparisons(dict(Four=four[..., 1:], Eight=eight))


def test_drop_both_methods_or_one_timepoint():
    old = np.full((4, 2, 6), .5)
    new = old.copy()
    new[..., 2] += .2
    a = T.compare(new, old, paired=True)
    b = T.compare(old, new, paired=False)
    assert a["verdict"] == "ahead" and b["verdict"] == "behind"
    assert len(a["omissions"]) == 6 and a["omissions"].count("ahead") == 5
    assert len(b["omissions"]) == 12 and b["omissions"].count("behind") == 11


def test_variation_ignores_common_spatial_patterns():
    clips = np.broadcast_to(np.arange(32).reshape(8, 2, 2), (2, 8, 2, 2)).copy()
    assert C.variation(clips) == dict(unique=1, spread=0)
    clips[1] += 6
    assert C.variation(clips) == dict(unique=2, spread=3)
