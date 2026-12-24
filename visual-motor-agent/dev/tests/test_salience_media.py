"""Check temporal pairing, exact letter marks and fixed question correspondence."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import salience_media as m
import shift_data


def test_exit_means_exclude_4500_and_use_paired_returns():
    table = {t: [[80-t/1000+i-k for k in range(5)] for i in range(6)] for t in m.SAVES}
    table[4500] = [[0]*5]*6
    stats = m.aggregate(table)
    assert stats["exits"][0][0] == 49
    assert [stats[key][0][0] for key in ("discs", "then", "late")] == [30, 28, 26]
    assert stats["drops"] == [2]*6
    # For A use practice at 4k through 52k and before return at 8k through 56k.
    assert stats["practiced"][0][0] == 52 and stats["before"][0][0] == 48
    assert [v[0] for v in stats["practiced"]] == [52, 53, 52, 47, 46]
    assert m.visit(4500) == "500 ticks into Breakout"


def test_letter_marks_are_per_cell_and_method():
    expected = np.arange(16, dtype=np.uint8)
    options = np.stack((expected, np.roll(expected, 1), expected.copy()))
    options[2, 2] = 8
    hits = m.matches(shift_data.render(expected[None]), shift_data.render(options[None]))
    assert hits == [[0xffff, 0, 0xffff ^ (1 << 2)]]


def test_copy_and_pretraining_mask_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "SAVES", (0, 60000))
    empty = dict(counts={k: dict(n=n, hits=0) for k, n in m.TOTALS.items()},
                 pct={k: 0 for k in m.TOTALS})
    for arm in m.ARMS:
        folder = tmp_path/arm
        folder.mkdir()
        for t in m.SAVES:
            sparse = empty if t and arm != "Dense" else None
            row = dict(tick=t, Full=empty, Copy=empty, Sparse=sparse)
            (folder/f"test_{t}.json").write_text(json.dumps(row))
    table = m.scores(tmp_path)
    assert table[0][3:5] == [None, None] and table[60000][4] == [0]*5
    path = tmp_path/"Top/test_0.json"
    path.write_text(json.dumps(dict(tick=0, Full=empty, Copy=empty, Sparse=empty)))
    with pytest.raises(ValueError, match="unexpected mask"):
        m.scores(tmp_path)


def test_fixed_sample_order_and_missing_initial_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "SAVES", (0, 4000))
    monkeypatch.setattr(m, "ROWS", {w: 3 for w in m.WORLDS})
    monkeypatch.setattr(m, "selection", lambda w: np.array([2, 0]))
    for t in m.SAVES:
        for j, (arm, mode) in enumerate(m.METHODS):
            if t == 0 and mode == "Sparse":
                continue
            folder = tmp_path/arm/"forecasts"
            folder.mkdir(parents=True, exist_ok=True)
            images = np.broadcast_to(np.arange(3, dtype=np.uint8)[:, None, None], (3, 64, 64))
            np.savez(folder/f"{t}_{mode}.npz", **{w+"_pixels": images+(10*j if t else 0) for w in m.WORLDS})
    predictions = m.forecasts(tmp_path)
    for world in m.WORLDS:
        assert predictions[0][world][0, :, 0, 0].tolist() == [2, 2, 2, 0, 0]
        assert predictions[4000][world][:, :, 0, 0].tolist() == [[2, 12, 22, 32, 42], [0, 10, 20, 30, 40]]
