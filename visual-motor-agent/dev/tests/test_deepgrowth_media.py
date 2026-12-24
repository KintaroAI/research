"""Synthetic checks for the native trial playback."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deepgrowth_media as m


def test_source_clocks():
    out, parent = Path("new"), Path("old")
    assert m.source(out, parent, "Base", 32) == parent/"Ordinary/forecasts/100032.npz"
    assert m.source(out, parent, "Base", 28) == out/"Base/forecasts/28.npz"
    assert m.source(out, parent, "Grown", 32) == out/"Grown/forecasts/32.npz"


def test_paired_groups_use_first_click_only():
    both, one, miss = (dict(hit=v) for v in ([4, 7], [8, 0], [0, 0]))
    result = m.pairs([one, both, miss, miss], [both, miss, one, miss])
    assert result == dict(both=[0], lost=[1], gained=[2], neither=[3])


def test_first_split_uses_test_order_at_earliest_difference():
    hit, miss = dict(hit=[5, 0]), dict(hit=[0, 0])
    d = dict(paired={str(t): dict(lost=0, gained=0) for t in m.TICKS})
    assert m.first_split(d, {}) is None
    d["paired"]["4"] = dict(lost=1, gained=1)
    runs = dict(Base={4: [hit, miss, hit]}, Grown={4: [hit, hit, miss]})
    assert m.first_split(d, runs) == (4, 1)


def test_packing_preserves_ties_and_raw_lead():
    sums = np.array([[123, 123, 81, 30, 50], [78, 60, 58, 43, 79]])
    row = dict(a="?C", b=[[0, 2]]*3, hit=[0, 0], sums=sums)
    packed = m.packed(row)
    assert packed == dict(row, sums=sums.tolist())
    assert m.crossing(None) == "Never seen"
    assert m.crossing([12, 16]) == "(12, 16]"


def test_illustrations_follow_the_disclosed_rule():
    hit, miss = dict(hit=[4, 0]), dict(hit=[0, 0])
    runs = dict(Base={32: [hit, miss, miss]}, Grown={32: [hit, hit, hit]})
    assert m.example(runs, 32, "gained") == (1, "gained")
    assert m.example(runs, 32, "lost") == (0, None)
