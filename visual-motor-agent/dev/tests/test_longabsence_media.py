"""Check boundary labels, return clocks and authenticated open score denominators."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import longabsence_media as m
from tencontest_eval import TOTALS


def test_each_exit_is_still_in_the_earlier_world():
    assert len(m.SAVES) == 41
    assert m.BOUNDARIES == (100000, 200000, 300000, 400000)
    assert [m.caption(t) for t in m.BOUNDARIES] == [
        "After A practice", "After Discs", "Before A returns", "End of A return"]
    assert [m.caption(t+500) for t in m.BOUNDARIES[:-1]] == [
        "500 ticks into Discs", "500 ticks into Breakout", "500 ticks back on A"]
    assert m.caption(300032) == "32 ticks back on A"


def test_discs_span_200k_and_ball_uses_the_higher_baseline():
    table = {t: [[0.]*5 for _ in m.ARMS] for t in m.SAVES}
    table[200000][0][1:4] = [74., 73., 17.]
    table[200000][1][3] = 3.
    table[300000][0][1:4] = [18., 10., 26.]
    table[300000][1][3] = 25.
    table[400000][0][1:4] = [69., 75., 99.]
    result = m.motion(table, [0., 0., 0., 15., 0.])
    assert result[0] == dict(floor=27., acquired=False, drops=[5., -2.])
    assert result[1]["floor"] == 25. and result[1]["acquired"]


def test_viewer_reads_misses_and_recovery_from_the_matching_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "ROWS", {w: 3 for w in m.WORLDS})
    monkeypatch.setattr(m, "selection", lambda w: np.array([2, 1]))
    monkeypatch.setattr(m, "letters", lambda *args: ([0.]*7, [0]*2))

    def report(rate, misses):
        counts = {k: dict(n=n, hits=round(n*rate) if k == "A" else 0) for k, n in TOTALS.items()}
        counts["ball"]["misses"] = misses
        return dict(counts=counts, pct={k: 100*v["hits"]/v["n"] for k, v in counts.items()})

    for i, arm in enumerate(m.ARMS):
        folder = tmp_path/arm
        (folder/"forecasts").mkdir(parents=True)
        for t in m.SAVES:
            # Performance recovers only after returning to A.
            delay = (32, 100, 500, 1000)[i]
            away = 100000 < t < 300000+delay
            row = dict(tick=t, Copy=report(0., 5), Full=report(.42 if away else .9, i if t else 0))
            (folder/f"test_{t}.json").write_text(json.dumps(row))
            a = np.broadcast_to(np.arange(3, dtype=np.uint8)[:, None, None], (3, 64, 64))
            np.savez(folder/"forecasts"/f"{t}_Full.npz", **{w+"_pixels": a+(10*i if t else 0) for w in m.WORLDS})
    table, baseline, missed, stats, images, _, _ = m.load(tmp_path)
    assert [r["return_delay"] for r in stats] == [32, 100, 500, 1000]
    assert all(not r["retained"] and r["first30"] == 100032 for r in stats)
    assert missed[300000] == [0, 1, 2, 3]
    assert images[200500]["A"][0, :, 0, 0].tolist() == [2, 12, 22, 32]
    assert baseline[0] == 0 and table[300000][0][0] < 50
    path = tmp_path/"Ordinary/test_0.json"
    row = json.loads(path.read_text())
    row["Full"]["counts"]["ball"]["misses"] = 1006
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="missing ball"):
        m.load(tmp_path)
