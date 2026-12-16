"""Task 00183. Check sample weighting, camera coordinates and the two forecast branches."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera_media as M


def test_scores_by_seed_and_offset(tmp_path):
    exam, seed, step, tick = np.indices((4, 2, 6, 6))
    stats = dict(ticks=M.TICKS, branch_ticks=(1, 8), steps=M.STEPS)
    for i, arm in enumerate(M.ARMS):
        a = (exam + 10 * seed + step + tick + i) / 30
        stats[f"{arm}_food"] = a
        stats[f"{arm}_branch_own"] = 1 - a[..., :2]
    pos, own = M.means(stats)
    np.testing.assert_allclose(pos["Silent"][1], (1.5 + 10 + 2.5 + np.arange(6) + 2) / 30)
    np.testing.assert_allclose(own["Given"][0], 1 - (1.5 + 2.5 + np.arange(2)) / 30)
    path = tmp_path / "scores.png"
    M.scores(stats, path)
    assert Image.open(path).width <= 960 and path.stat().st_size <= 200 * 1024
    with pytest.raises(ValueError, match="Given"):
        M.means(dict(stats, Given_food=a[:2]))


@pytest.fixture
def scenes(monkeypatch):
    pixels = np.random.default_rng(23).integers(256, size=(2, 150, 64, 64), dtype=np.uint8)
    exam = SimpleNamespace(seed=3001, kind="watch", frames=pixels, E=2, T=150)
    e, s = np.array([0, 0, 1, 1]), np.array([25, 30, 34, 36])
    monkeypatch.setattr(M, "examples", lambda exam: (e, s))
    return exam, *M.scenes(exam)


def test_history_and_ground_truth_follow_camera_coordinates(scenes):
    exam, branch, regular = scenes
    _, offsets = M.E.camera_path(exam)
    end = regular.starts[0]
    dx, dy = offsets[0, end]
    for i, direction in enumerate((-1, 1)):
        np.testing.assert_array_equal(branch.observed[i], regular.observed[0])
        np.testing.assert_array_equal(branch.moves[i, :24], regular.moves[0, :24])
        for tick in range(1, 9):
            assert tuple(branch.moves[i, 23 + tick]) == (direction, 0)
            truth = np.roll(exam.frames[0, end + tick], (-dy, -dx - tick * direction), axis=(0, 1))
            np.testing.assert_array_equal(branch.truth[i, tick - 1], truth)
    assert regular.moves.shape == (4, 128, 2) and regular.truth.shape == (4, 100, 64, 64)
    for i, (copy, start) in enumerate(zip(regular.copies, regular.starts)):
        dx, dy = offsets[copy, start + 100]
        np.testing.assert_array_equal(regular.truth[i, -1], np.roll(exam.frames[copy, start + 100], (-dy, -dx), (0, 1)))


def test_controls_match_and_movie_uses_each_seed(tmp_path, monkeypatch, scenes):
    exam, branch, regular = scenes
    loaded = []

    def load(path, device):
        assert device == "cpu" and path.name == "ckpt_00120000.pt"
        arm, seed = path.parent.name.split("_s")
        loaded.append((arm, int(seed)))
        return SimpleNamespace(cfg={"commands": int(arm == "Given")}, seed=int(seed))

    def predict(model, observed, moves, horizon, shown):
        if not model.cfg["commands"]:
            assert shown
        values = np.full((len(observed), horizon, 64, 64), model.seed * 40, dtype=np.uint8)
        if model.cfg["commands"] and shown:
            values += (moves[:, 24, 0] > 0)[:, None, None, None]
        return values

    monkeypatch.setattr(M.C, "load", load)
    monkeypatch.setattr(M.E, "predict", predict)
    M.predict(tmp_path, branch, regular)
    assert loaded == [("Given", 1), ("Silent", 1), ("Given", 2), ("Silent", 2)]
    for seed in (1, 2):
        assert branch.forecasts["Given", seed][:, 0, 0, 0].tolist() == [seed * 40, seed * 40 + 1]
        for arm in ("Hidden", "Silent"):
            left, right = branch.forecasts[arm, seed]
            np.testing.assert_array_equal(left, right)
    path = tmp_path / "branches.png"
    M.branches_image(branch, path)
    assert Image.open(path).width <= 960 and path.stat().st_size <= 200 * 1024
    for i, frame in enumerate(M.movie_segment(branch, [(0, 1), (1, 1)], "Left and right", True)):
        if i == 30:  # 24 observations and six held frames, then the first forecast
            assert frame[76, 424, 0] == 40 and frame[340, 424, 0] == 41
            assert frame[76, 688, 0] == frame[340, 688, 0] == 40
    assert i == 71
    monkeypatch.setattr(M, "movie_segment", lambda _, rows, title, paired: [(rows, paired)])
    clips = list(M.movie_frames(branch, regular))
    assert clips[:2] == [([(0, seed), (1, seed)], True) for seed in (1, 2)]
    assert clips[2:] == [([(i, 1), (i, 2)], False) for i in range(4)]
