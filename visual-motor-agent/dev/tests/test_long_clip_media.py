"""vm-00159. Check the plotted measurement windows and the order of the movie panels."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import long_clip_media as M


def test_training_and_last_quarter_curves():
    exam, seed, step, tick = np.indices((4, 2, 24, 16))
    a = (exam + 5 * seed + step + tick) / 100
    line = a[:, 0, 0]
    summary = {"Four_food": a, "Eight_food": 1 - a, "line_food": line}
    history, floor = M.curves(summary, "food", 8)
    np.testing.assert_allclose(history["Four"][0], (1.5 + np.arange(24) + 7) / 100)
    np.testing.assert_allclose(history["Eight"][1], 1 - (1.5 + 5 + np.arange(24) + 7) / 100)
    np.testing.assert_allclose(floor, np.full(24, .085))
    final, floor = M.curves(summary, "food")
    np.testing.assert_allclose(final["Four"][1], (1.5 + 5 + 20.5 + np.arange(16)) / 100)
    np.testing.assert_allclose(final["Eight"][0], 1 - (1.5 + 20.5 + np.arange(16)) / 100)
    np.testing.assert_allclose(floor, (1.5 + np.arange(16)) / 100)
    # A summary from a short experiment must not pass as a long run.
    summary["Four_food"] = a[:, :, :6]
    with pytest.raises(ValueError):
        M.curves(summary, "food")


def test_video_uses_each_duration_and_both_seeds(tmp_path, monkeypatch):
    def load(run, step, device):
        assert device == "cpu"
        clip = 4 if run.name.startswith("Four_") else 8
        cfg = SimpleNamespace(clip=clip, cfg={"joint": 1})
        return SimpleNamespace(model=cfg, key=(run.name, step), close=lambda: None)

    def dreams(model, exam, e, s, horizon):
        assert horizon == 16
        return np.array([(*model.key, start) for start in s], dtype=object), None

    def capture(exam, e, s, columns, **kwargs):
        yield columns

    monkeypatch.setattr(M.L, "Latent", load)
    monkeypatch.setattr(M.W, "dreams", dreams)
    monkeypatch.setattr(M.V, "frames", capture)
    e, s = [0, 0, 1, 1], [200, 1075, 200, 325]
    preds = M.predictions(tmp_path, None, e, s)
    scenes = list(M.movie_frames(None, e, s, preds))
    assert len(scenes) == 4
    expected = [("Four", 60000), ("Four", 240000), ("Eight", 60000), ("Eight", 240000)]
    for scene, start in zip(scenes, s):
        assert len(scene) == 4
        for (label, rows), (arm, step) in zip(scene, expected):
            assert rows.tolist() == [[f"{arm}_s{seed}", step, start] for seed in (1, 2)]
            assert label == f"{4 if arm == 'Four' else 8} frames per grid · {step//1000}k"
