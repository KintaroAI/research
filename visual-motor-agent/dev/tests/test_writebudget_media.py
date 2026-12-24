"""Validate the archived controls, sampled crossing times and paired retention."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import writebudget_media as m
from tencontest_eval import TOTALS


def test_pair_uses_adjacent_saved_breakout_exits():
    table = {t: [[0.]*5 for _ in m.ARMS] for t in m.SAVES}
    # Ignore 4.5k within a visit, 236k after Discs and 238k after A.
    for t in (4500, 6000, 180000, 236000, 238000, 240000):
        table[t][1][3] = 12.
    assert m.crossing(table, 1, 12.) == dict(first=6000, pair=[180000, 240000])
    table[180000][1][3] = 11.9
    assert m.crossing(table, 1, 12.) == dict(first=6000, pair=None)
    assert m.crossing(table, 0, 12.) == dict(first=None, pair=None)


def test_comparison_checks_both_disc_types_and_ignores_dense():
    groups = [[[75., 71., 70.], [75., 69., 67.], [99., 99., 99.]] for _ in range(5)]
    groups[3][1][0] += 5.
    result = m.tradeoff(groups, True)
    assert result["passed"] and result["ball"] == 5.
    assert result["discs"]["Food"] == dict(before=-3., extra=3., passed=True)
    assert not m.tradeoff(groups, False)["passed"]
    # Unacceptable extra drop even though the final difference is within three.
    groups[2][1][0] += .1
    assert not m.tradeoff(groups, True)["passed"]
    groups[2][1] = [65., 63., 62.]
    assert not m.tradeoff(groups, True)["passed"]
    groups[2][1] = groups[2][0]
    groups[3][1][0] -= .1
    assert not m.tradeoff(groups, True)["passed"]


def test_digest_checks_cover_both_files_of_both_controls(tmp_path, monkeypatch):
    out, control = tmp_path/"new", tmp_path/"archived"
    monkeypatch.setattr(m, "SAVES", (0, 6000))
    monkeypatch.setattr(m, "ROWS", {w: 3 for w in m.WORLDS})
    monkeypatch.setattr(m, "selection", lambda w: np.array([2, 1]))
    monkeypatch.setattr(m, "letters", lambda *args: ([0.]*7, [0]*2))
    monkeypatch.setattr(m, "traits", lambda rows: {})
    zero = dict(counts={k: dict(n=n, hits=0) for k, n in TOTALS.items()}, pct={k: 0. for k in TOTALS})
    entries = []
    for i, arm in enumerate(m.ARMS):
        root = out if arm == "Thirty" else control
        (root/arm/"forecasts").mkdir(parents=True)
        for t in m.SAVES:
            test = root/arm/f"test_{t}.json"
            test.write_text(json.dumps(dict(tick=t, Full=zero, Copy=zero)))
            a = np.broadcast_to(np.arange(3, dtype=np.uint8)[:, None, None], (3, 64, 64))
            img = root/arm/f"forecasts/{t}_Full.npz"
            np.savez(img, **{w+"_pixels": a+(10*i if t else 0) for w in m.WORLDS})
            if root == control:
                for path in (test, img):
                    entries.append(hashlib.sha256(path.read_bytes()).hexdigest()+"  "+str(path.relative_to(root)))
    manifest = control/"SHA256RESULT"
    manifest.write_text("\n".join(entries)+"\n")
    monkeypatch.setattr(m, "CONTROL", hashlib.sha256(manifest.read_bytes()).hexdigest())
    images = m.load(out, control)[2]
    for w in m.WORLDS:
        assert images[6000][w][:, :, 0, 0].tolist() == [[2, 12, 22], [1, 11, 21]]
    for arm in ("Random", "Dense"):
        for name in ("test_6000.json", "forecasts/6000_Full.npz"):
            path = control/arm/name
            original = path.read_bytes()
            path.write_bytes(original+b" ")
            with pytest.raises(ValueError, match="manifest"):
                m.load(out, control)
            path.write_bytes(original)
    manifest.write_bytes(manifest.read_bytes()+b" ")
    with pytest.raises(ValueError, match="manifest"):
        m.load(out, control)
