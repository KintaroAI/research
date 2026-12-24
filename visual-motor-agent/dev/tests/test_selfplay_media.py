"""Synthetic tests of the two feedback interfaces and what is shown to the reader."""
import base64
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import selfplay_media as media


def test_unrounded_choice_survives_a_display_tie():
    cells = np.full((2, 4, 5, 8, 8), 0.25, dtype=np.float32)
    cells[1, 2, 3, 0, 5] += 1e-5
    raw, totals = media.signals(cells, "Raw")
    standard, _ = media.signals(np.rint(255*cells).astype(np.uint8), "Standard")
    assert raw.tolist() == [b"?", b"R"]
    assert standard.tolist() == [b"?", b"?"]
    assert totals[1, 3] > totals[1, 0]
    assert totals[1, 3] == 255*cells[1, :, 3].astype(np.float64).sum()
    cells[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid raw pixels"):
        media.signals(cells, "Raw")


def test_teacher_denominator_counts_every_issued_command():
    row = dict(moves=2111, correct_moves=1733, hit=177, n=180)
    test = dict(scores={"500": dict(held=row)})
    d = dict(results={"Lit": dict(arms={"Raw": test})})
    assert media.rate(d, "Lit", "Raw", 500) == 100*177/180
    assert media.rate(d, "Lit", "Raw", 500, "correct_moves") == 100*1733/2111


def test_illustrations_take_first_of_each_direction():
    win, miss = dict(hit=[2, 0]), dict(hit=[0, 0])
    runs = {m: {"Raw": {t: [win, win, win] for t in media.TICKS}} for m in media.MODES}
    runs["Lit"]["Raw"][1] = [win, miss, miss]
    runs["Raw"]["Raw"][32][0] = miss
    runs["Lit"]["Raw"][500][2] = miss
    clips = media.shots(runs)
    assert [clip for clip in clips if clip[-1]] == [("Raw", 1, 1, "Raw"), ("Raw", 32, 0, "Lit")]
    assert len([c for c in clips if c[:3] == ("Raw", 32, 0)]) == 1
    assert ("Standard", 100000, 0, None) in clips


def test_packed_replays_keep_both_tests_and_full_precision(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "shots", lambda runs: [])
    row = dict(hit=[1, 0], a="C", b=[[0, 0], [0, 0]], sums=np.array([[0, 0, 0, 0, 1.00000001]]))
    runs = {m: {a: {0: [row]} for a in media.TESTS} for m in media.MODES}
    media.dashboard(tmp_path, dict(number=419), runs)
    viewer = (tmp_path/"comparison.html").read_text()
    data = json.loads(viewer.split('type="application/json">')[1].split("</script>")[0])
    unpacked = json.loads(zlib.decompress(base64.b64decode(data["archive"])))
    for mode in media.MODES:
        for test in media.TESTS:
            assert unpacked[mode][test]["0"][0] == media.packed(row)
