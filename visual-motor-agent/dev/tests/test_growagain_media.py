"""Synthetic checks for the second growth viewer."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import growagain_media as media


def test_paths_use_shared_history_then_the_insertion_test():
    roots = tuple(map(Path, ("new", "parent", "growth", "rates")))
    assert media.source(*roots, "Base", 32) == Path("parent/Ordinary/forecasts/100032.npz")
    assert media.source(*roots, "Base", 28) == Path("growth/Base/forecasts/28.npz")
    assert media.source(*roots, "Grown", 12) == Path("growth/Grown/forecasts/12.npz")
    assert media.source(*roots, "Hundredth", 100000) == Path("rates/Hundredth/forecasts/100000.npz")
    assert media.source(*roots, "Slow", 0) == Path("new/Slow/forecasts/0.npz")
    assert media.source(*roots, "Again", 10000) == Path("rates/Hundredth/forecasts/10000.npz")
    assert media.source(*roots, "Again", 100000) == Path("new/Again/forecasts/100000.npz")
    assert media.source(*roots, "Again", 200000) == Path("new/Again/forecasts/200000.npz")
    assert 100500 not in media.TICKS and 110000 not in media.TICKS


def test_identical_forecasts_check_pixels_not_just_success(tmp_path):
    left, right = tmp_path/"left.npz", tmp_path/"right.npz"
    np.savez(left, hit=[1], forecasts=[99])
    np.savez(right, hit=[1], forecasts=[99])
    media.identical(left, right)
    np.savez(right, hit=[1], forecasts=[100])
    with pytest.raises(AssertionError, match="forecasts"):
        media.identical(left, right)


def test_fixed_boards_and_first_disagreement_once():
    miss, one, both = (dict(hit=v) for v in ([0, 0], [7, 0], [7, 10]))
    runs = {a: {100000: [one, both, one], 200000: [miss, one, both]} for a in media.ARMS}
    runs["Slow"][100000] = [both, miss, miss]
    runs["Slow"][200000] = [both, miss, one]
    runs["Again"][200000] = [one, miss, miss]
    assert media.shots(runs) == [(0, 0, []), (500, 0, []), (100000, 0, []),
                                (100000, 1, ["Slow"]), (200000, 0, ["Slow", "Again"])]


def test_paired_counts_follow_hundredth_and_shared_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "TICKS", (32,))
    monkeypatch.setattr(media.depth, "records", lambda f, a, layouts: (None, [dict(hit=[a, 0])]))
    arms = {a: dict(scores={"32": int(a != "Slow")}) for a in media.ARMS}
    pairs = {a: {"32": dict(both=1, lost=0, gained=0, neither=0)} for a in media.ARMS}
    pairs["Slow"]["32"].update(lost=1, both=0)
    summary = dict(number=416, ticks=[32], paired=pairs, arms=arms)
    file = tmp_path/"summary.json"
    file.write_text(json.dumps(summary))
    _, runs = media.collect(tmp_path, tmp_path, tmp_path, tmp_path)
    assert runs["Hundredth"][32] is runs["Again"][32]
    pairs["Slow"]["32"].update(gained=1, lost=0)
    file.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="Wrong paired counts"):
        media.collect(tmp_path, tmp_path, tmp_path, tmp_path)
    arms["Again"]["scores"]["32"] = 0
    file.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="shared prefix"):
        media.collect(tmp_path, tmp_path, tmp_path, tmp_path)
