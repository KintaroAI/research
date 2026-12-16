"""Fixed court histories and the corresponding columns in the gap figures."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import court_memory_media as C


def test_hit_pair_and_all_columns(tmp_path, monkeypatch):
    e, s = np.arange(16), np.full(16, 700)
    values = (e[:, None] + np.arange(773)).astype(np.uint8)
    frames = np.broadcast_to(values[:, :, None, None], (16, 773, 8, 8))
    exam = SimpleNamespace(kind="breakout", seed=3001, S=8, frames=frames, regular=lambda: (e, s))
    monkeypatch.setattr(C, "scenes", lambda _: ([0, 0], [200, 700], ["flight", "hit"]))
    monkeypatch.setattr(C.P, "fingerprint", lambda _: C.MARKS[C.EXAM])
    idx, obs = C.pair(exam)
    np.testing.assert_array_equal(idx, [0, 8])
    np.testing.assert_array_equal(obs.numpy(), np.tile(frames[idx, 637:701], (C.P.BATCH // 2, 1, 1, 1)))

    marks = []
    monkeypatch.setattr(C.V, "outlines", lambda d, ex, copy, t, *args: marks.append((copy, t)))
    for gap in (32, 64):
        preds = {}
        for seed in (1, 2):
            def pixels(a, b):
                return np.broadcast_to(np.array([a, b], np.uint8)[:, None, None], (2, 8, 8))
            a, b = 10 * seed, 10 * seed + 1
            preds[seed, "Carry"] = {("", gap): pixels(a, b), ("swap_", gap): pixels(b, a),
                                    ("reset_", gap): pixels(30, 30)}
            preds[seed, "Recent"] = {("", gap): pixels(40, 40)}
            preds[seed, "Single"] = {("", gap): pixels(50, 51)}
        path = tmp_path / f"gap{gap}.png"
        C.panel(exam, e[idx], s[idx], preds, gap, path)
        with Image.open(path) as im:
            assert im.width == 960 and path.stat().st_size < 200000
            out = np.asarray(im.convert("RGB"))
        for seed, row in ((1, 190), (2, 444)):
            for i, copy in enumerate(idx):
                expected = [values[copy, 700], values[copy, 708 + gap], 10*seed+i, 10*seed+1-i, 30, 40, 50+i]
                np.testing.assert_array_equal(out[row + 122*i, [140, 262, 394, 516, 638, 770, 892], 0], expected)
    assert marks == [(0, 740), (8, 740)] * 2 + [(0, 772), (8, 772)] * 2
    exam.seed = 3002
    with pytest.raises(ValueError, match="3001"):
        C.pair(exam)
