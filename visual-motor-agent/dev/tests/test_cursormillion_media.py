"""Synthetic checks for cumulative time, restored baselines and paired examples."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursormillion_media as media


def sample():
    d = {"arms": {}}
    for a in media.ARMS:
        width = int(a[1:])
        rows = {}
        for t in media.TICKS:
            lower = 192 if t < media.MILLION else 48 if t == media.MILLION else 24
            rows[str(t)] = dict(held=dict(hit=144 if width >= lower else 143, n=180))
        d["arms"][a] = media.checks.summarize(width, media.TICKS, rows, {})
    return d


def test_one_million_total_is_not_one_million_extra():
    d = sample()
    assert tuple(map(media.short, (100000, 1000000, 1100000))) == ("100k", "1M", "1.1M")
    assert media.smallest_at(d, 100000) == "W192"
    assert media.smallest_at(d, 1000000) == "W48"
    assert media.smallest(d, "sustained") == "W48"
    assert media.smallest_at(d, 1100000) == media.illustration(d) == "W24"


def test_first_drop_includes_loss_after_resumption():
    d = sample()
    d["arms"]["W192"]["scores"]["125000"]["held"]["hit"] = 143
    assert media.first_drop(d, "W192") == 125000
    assert media.first_drop(d, "W4") is None
    assert media.first_drop(d, "W48") is None


def test_video_chooses_both_directions_for_the_same_model():
    d = sample()
    miss, hit, two = (dict(hit=v) for v in ([0, 0], [6, 0], [5, 9]))
    rows = {"W24": {100000: [hit, miss, two, hit], 1100000: [two, hit, miss, miss]}}
    assert media.shots(d, rows) == ([(t, 0, None) for t in media.TICKS]
                                    + [(1100000, 1, "gained"), (1100000, 2, "lost")])
    for a in media.ARMS:
        d["arms"][a]["strong"] = False
    assert media.illustration(d) == "W192"


def test_media_verifies_its_own_baseline(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(media, "TICKS", (media.START, media.FINAL))
    monkeypatch.setattr(media, "ARMS", ("W192", "W4"))
    monkeypatch.setattr(media, "manifest", lambda *args: {})
    monkeypatch.setattr(media, "verified", lambda root, files, path: root/path)
    monkeypatch.setattr(media.widths_checks, "inputs", lambda parent: (None,))
    monkeypatch.setattr(media.checks, "summarize",
                        lambda w, t, scores, commands: dict(scores=scores, opening=commands))
    monkeypatch.setattr(media, "records", lambda data, score, starts:
                        [dict(a="C", hit=[int(data["value"][0]), 0])])
    old, current = tmp_path/"widths", tmp_path/"out"
    d = dict(number=418, ticks=media.TICKS, arms={}, paired={})
    for a in media.ARMS:
        d["paired"][a] = {}
        d["arms"][a] = dict(scores={}, opening={})
        for t in media.TICKS:
            path = Path(a)/"forecasts"/f"{t}.npz"
            hit = int(a == "W192" or t == media.FINAL)
            for target in [current, old] if t == media.START else [current]:
                (target/path).parent.mkdir(exist_ok=True, parents=True)
                np.savez(target/path, value=[hit])
            d["arms"][a]["scores"][str(t)] = {}
            d["arms"][a]["opening"][str(t)] = {k: int(k == "C") for k in "UDLRC?"}
            d["paired"][a][str(t)] = dict(both=int(a == "W192"), gained=int(a == "W4" and hit),
                                            lost=0, neither=int(not hit))
    (current/"summary.json").write_text(json.dumps(d))
    media.collect(current, tmp_path, old)
    np.savez(old/"W4/forecasts/100000.npz", value=[1])
    with pytest.raises(AssertionError):
        media.collect(current, tmp_path, old)
