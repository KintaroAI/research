"""vm-00160. Check the checkpoint alignment and the paired scenes."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import two_block_media as M


def test_checkpoint_schedules_and_averages():
    exam, seed, step, tick = np.indices((4, 2, 12, 16))
    a = (exam + 5 * seed + step + tick) / 80
    summary = {"Feed_food": a, "Teacher_food": 1 - a, "Four_food": a[:, :, 1::2], "line_food": a[:, 0, 0]}
    history, line = M.series(summary, "food", 8)
    for arm in ("Feed", "Teacher"):
        np.testing.assert_array_equal(history[arm][0], np.arange(5, 61, 5))
    np.testing.assert_array_equal(history["Four"][0], np.arange(10, 61, 10))
    np.testing.assert_allclose(history["Feed"][1][0], (1.5 + np.arange(12) + 7) / 80)
    np.testing.assert_allclose(history["Four"][1][1], (1.5 + 5 + np.arange(1, 12, 2) + 7) / 80)
    np.testing.assert_allclose(line, np.full(12, 8.5 / 80))

    forecast, line = M.series(summary, "food")
    # In units of 5k, the 35k–60k window has mean index 8.5 for the two new runs
    # and 9 for the three checkpoints available from the reference.
    np.testing.assert_allclose(forecast["Feed"][1][0], (1.5 + 8.5 + np.arange(16)) / 80)
    np.testing.assert_allclose(forecast["Teacher"][1][1], 1 - (1.5 + 5 + 8.5 + np.arange(16)) / 80)
    np.testing.assert_allclose(forecast["Four"][1][0], (1.5 + 9 + np.arange(16)) / 80)
    np.testing.assert_allclose(line, (1.5 + np.arange(16)) / 80)
    with pytest.raises(ValueError, match="Four"):
        M.series(dict(summary, Four_food=a), "food")


def test_60k_forecasts_use_both_seeds_and_the_archived_reference(tmp_path, monkeypatch):
    out, ref = tmp_path / "new", tmp_path / "reference"

    def load(run, step, device):
        assert device == "cpu" and step == 60000
        arm = run.name.split("_")[0]
        assert run.parent == (ref if arm == "Four" else out)
        cfg = {"clip": 4, "joint": 1}
        if arm != "Four":
            cfg["two_blocks"] = {"Feed": 1, "Teacher": 2}[arm]
        return SimpleNamespace(model=SimpleNamespace(cfg=cfg), name=run.name, close=lambda: None)

    def dreams(model, exam, e, s, horizon):
        assert horizon == 16
        return np.array([f"{model.name}@{start}" for start in s]), None

    def capture(exam, e, s, columns, **kwargs):
        yield e, s, columns

    monkeypatch.setattr(M.L, "Latent", load)
    monkeypatch.setattr(M.W, "dreams", dreams)
    monkeypatch.setattr(M.V, "frames", capture)
    e, s = [0, 0, 1, 1], [200, 1075, 200, 325]
    preds = M.predictions(out, ref, None, e, s)
    scenes = list(M.movie_frames(None, e, s, preds))
    assert len(scenes) == 4
    for (copies, starts, columns), world, start in zip(scenes, e, s):
        assert copies == [world] * 2 and starts == [start] * 2
        assert [arm for arm, _ in columns] == ["Feed", "Teacher", "Four"]
        for arm, rows in columns:
            assert rows.tolist() == [f"{arm}_s{seed}@{start}" for seed in (1, 2)]

    monkeypatch.setattr(M.L, "Latent", lambda run, **kw: load(out / "Teacher_s1", **kw))
    with pytest.raises(ValueError, match="Feed_s1"):
        M.predictions(out, ref, None, e, s)
