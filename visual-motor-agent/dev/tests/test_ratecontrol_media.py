"""Check the exit schedule, pooled ages, per-board flags and acquisition comparisons."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ratecontrol_media as m
from shift_data import render
from shift_scores import GLYPHS
from tencontest_eval import TOTALS


def test_practice_and_return_align_with_the_correct_world():
    table = {t: [[t//1000+100*mth+k for k in range(5)] for mth in range(2)] for t in m.SAVES}
    assert len(table) == 67 and m.visit(4500) == "500 ticks into Breakout"
    assert m.visit(996000) == "After Breakout" and m.visit(m.END) == "After A"
    phases = m.phases(table)
    for k, mean in enumerate((988, 986, 986, 990, 990)):
        for i in (0, 1):
            assert phases[k][i] == [mean+100*i+k+offset for offset in (0, 2, 4)]
    assert m.BEFORE_A == (986000, 992000, 998000)


def test_age_averages_and_fixed_examples_use_different_denominators():
    # Only some missed letters are on the four boards used for the gallery.
    ids = np.broadcast_to(np.arange(16, dtype=np.uint8), (7, 128, 16)).copy()
    expected = GLYPHS[ids]
    ids[1, 0, 0] = 1
    ids[2, 17] = np.roll(ids[2, 17], 1)
    ids[6, 96, 15] = 0
    images = render(ids.reshape(-1, 16))
    score = 100*(1-18/14336)
    rates, masks = m.letters(images, expected, score)
    assert rates == [100*(1-n/2048) for n in (0, 1, 16, 0, 0, 0, 1)]
    assert masks == [0xffff, 0xfffe]+[0xffff]*25+[0x7fff]
    with pytest.raises(ValueError, match="disagree"):
        m.letters(images, expected, 100.)


def test_scores_use_both_ball_exits_and_exclude_final_letter_practice(tmp_path):
    def report(letters, ball):
        hits = dict(A=letters, ball=ball)
        return dict(counts={k: dict(n=n, hits=hits.get(k, 0)) for k, n in TOTALS.items()},
                    pct={k: 100*hits.get(k, 0)/n for k, n in TOTALS.items()})

    for i, arm in enumerate(m.ARMS):
        folder = tmp_path/arm
        folder.mkdir()
        for t in m.SAVES:
            letters = 14000 if t in m.AFTER_A else 12000
            if t == m.END:
                letters = 0
            # Copy with 50 hits beats the 4k forecast of 40. 101 extra hits are needed.
            ball = 151 if t in m.LATE else 40
            if i and t == 990000:
                ball = 150
            row = dict(tick=t, Full=report(letters, ball), Copy=report(0, 50))
            (folder/f"test_{t}.json").write_text(json.dumps(row))
    table, results = m.scores(tmp_path)
    assert table[m.END][0][0] == 0
    assert results["trials"]["Random"]["joint"]
    assert results["trials"]["Dense"]["retained"]
    assert results["trials"]["Dense"]["ball_pass"] == [False, True]
    assert not results["trials"]["Dense"]["joint"]
    path = tmp_path/"Dense/test_60000.json"
    row = json.loads(path.read_text())
    row["Copy"] = report(0, 0)
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Copy changed"):
        m.scores(tmp_path)
