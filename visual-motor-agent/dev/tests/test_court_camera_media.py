"""Task 00193. Court panels follow the moving camera through both axes and wrap at the edges."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
import court_camera_media as M


def test_average_exams_and_saves_separately_by_seed(tmp_path):
    a = dict(ticks=M.E.TICKS, steps=M.E.STEPS, branch_ticks=(1, 8))
    exam, seed, save, tick = np.indices((4, 2, 6, 6))
    for i, arm in enumerate(M.ARMS):
        values = (exam + seed * 10 + save + tick + i) / 30
        a[f"{arm}_ball"] = values
        a[f"{arm}_paddle"] = 1 - values
        a[f"{arm}_branch_ball"] = values[..., :2] + .1
        a[f"{arm}_branch_paddle"] = 1 - values[..., :2] - .1
        a[f"{arm}_branch_own"] = np.full((4, 2, 6, 2), .91 if arm == "Given" else .5)
    data = M.means(a)
    want = (1.5 + 10 + 2.5 + np.arange(6)) / 30
    np.testing.assert_allclose(data["Given", "ball"][1], want)
    np.testing.assert_allclose(data["Given", "paddle"][1], 1 - want)
    np.testing.assert_allclose(data["Given", "branch_ball"][1], want[:2] + .1)
    np.testing.assert_allclose(data["Given", "branch_paddle"][1], 1 - want[:2] - .1)
    path = tmp_path / "scores.png"
    M.scores(a, path)
    with Image.open(path) as im:
        assert im.width <= 960 and path.stat().st_size < 200000
    with pytest.raises(ValueError):
        M.means(dict(a, Given_ball=values[..., :2]))
    a["Silent_branch_own"][0, 0, 0, 0] += .1
    with pytest.raises(AssertionError):
        M.means(a)


@pytest.fixture
def views(monkeypatch):
    frames = np.zeros((2, 160, 64, 64), dtype=np.uint8)
    frames[:, :, :2, :] = frames[:, :, :, :2] = frames[:, :, :, -2:] = 90
    frames[:, :, 60:62, 28:40] = 180
    frames[:, :, 33:35, 30:32] = 255
    exam = SimpleNamespace(frames=frames, seed=3001, kind="breakout", E=2, T=160)
    e, s = np.array([0, 0, 1, 1]), np.array([31, 37, 44, 52])
    monkeypatch.setattr(M, "court_scenes", lambda _: (e, s, []))
    moves = np.zeros((exam.E, exam.T, 2), dtype=int)
    moves[:, 1:] = (1, -1)
    monkeypatch.setattr(M.E, "camera_path", lambda _: (moves, moves.cumsum(1)))
    return exam, *M.scenes(exam)


def test_wrapped_observations_and_both_real_futures(views):
    exam, branch, regular = views
    assert regular.moves.shape == (4, 128, 2)
    assert regular.truth.shape == (4, 100, 64, 64)
    for i, (copy, start) in enumerate(zip(regular.copies, regular.starts)):
        for tick in (-23, 0, 1, 8, 100):
            t = start + tick
            expected = np.roll(exam.frames[copy, t], (t, -t), axis=(0, 1))
            actual = regular.observed[i, tick + 23] if tick <= 0 else regular.truth[i, tick - 1]
            np.testing.assert_array_equal(actual, expected)
    for i, dx in enumerate((-1, 1)):
        np.testing.assert_array_equal(branch.observed[i], regular.observed[0])
        np.testing.assert_array_equal(branch.moves[i, :24], regular.moves[0, :24])
        for t in range(1, 9):
            assert tuple(branch.moves[i, 23 + t]) == (dx, 0)
            expected = np.roll(exam.frames[0, 31+t], (31, -31 - dx*t), axis=(0, 1))
            np.testing.assert_array_equal(branch.truth[i, t-1], expected)


def test_controls_and_raw_movie_pixels(views, tmp_path, monkeypatch):
    _, branch, regular = views

    def load(path, device):
        assert device == "cpu" and path.name == "ckpt_00120000.pt"
        given = path.parent.name.startswith("Given")

        def forecast(x, moves, horizon, shown):
            offsets = moves[:, 24:24+horizon].cumsum(1).numpy()
            if not (given and shown):
                offsets.fill(0)
            return torch.from_numpy(M.C.translate(x[:, -1:].expand(-1, horizon, -1, -1).numpy(), offsets))

        return SimpleNamespace(cfg={"commands": int(given)}, forecast=forecast)

    monkeypatch.setattr(M.C, "load", load)
    M.predict(tmp_path, branch, regular)
    for seed in (1, 2):
        np.testing.assert_array_equal(branch.forecasts["Given", seed], branch.truth)
        for arm in ("Silent", "Hidden"):
            left, right = branch.forecasts[arm, seed]
            np.testing.assert_array_equal(left, right)
    path = tmp_path / "branches.png"
    M.branches_image(branch, path)
    with Image.open(path) as im:
        assert im.width <= 960 and path.stat().st_size < 200000
        for row, x in enumerate((540, 851)):
            true = Image.fromarray(branch.truth[row, 7]).resize((94, 94), Image.Resampling.NEAREST)
            tile = im.convert("L").crop((x, 127, x + 94, 221))
            np.testing.assert_array_equal(np.asarray(tile) > 225, np.asarray(true) > 225)
    for i, frame in enumerate(M.movie_frames(branch, regular)):
        if i in (30, 51):  # First branch forecast and the eighth, with three repeats each.
            for case, y in enumerate((76, 340)):
                truth = branch.truth[case, 0 if i == 30 else 7]
                for x in (160, 424):
                    np.testing.assert_array_equal(frame[y:y+256:4, x:x+256:4, 0], truth)
                for x in (688, 952):
                    np.testing.assert_array_equal(frame[y:y+256:4, x:x+256:4, 0], branch.observed[case, -1])
        if i == 178:  # Two branch clips, then 24 observed frames and ten repeats.
            np.testing.assert_array_equal(frame[76:332:4, 160:416:4, 0], regular.truth[0, 0])
            break
    assert i == 178
