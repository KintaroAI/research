"""Synthetic coverage of phase alignment, score replay and the +16 video pause."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import cadence_media as M


def sample():
    data = dict(cycles=[160000, 200000, 240000], ticks=[8, 16, 32])
    exam, seed, cycle, tick = np.indices((4, 2, 3, 3))
    for i, arm in enumerate(("Tick", "Short", "Long", "Balance")):
        for j, view in enumerate(M.A.views(arm)):
            for last in ("court", "discs"):
                for d, field in (("court", "ball"), ("discs", "food")):
                    base = 10*i + 2*j + 6*(last == "discs") + 4*(d == "court")
                    data[f"{arm}_{view}_{last}_{d}_{field}"] = (base + exam + 10*seed + 6*cycle + 8*tick)/100
    return data


def test_series_averages_recordings_and_cycles_within_each_seed_and_last_world():
    data = sample()
    scores = M.series(data)
    np.testing.assert_allclose(scores["Tick", "Live", "court", "discs"], [.155, .255])
    np.testing.assert_allclose(scores["Short", "Reward", "discs", "court"], [.455, .555])
    np.testing.assert_allclose(scores["Long", "H7000", "discs", "discs"], [.455, .555])
    np.testing.assert_allclose(scores["Balance", "H100000", "court", "court"], [.575, .675])
    key = "Short_Control_court_discs_food"
    data[key][0, 0, 1, 1] = np.nan
    with pytest.raises(ValueError, match=key):
        M.series(data)
    with pytest.raises(AssertionError):
        M.series(dict(data, cycles=[140000, 200000, 240000]))


def test_charts_only_uses_no_models_or_recordings(tmp_path):
    data = sample()
    data["Short_Reward_discs_court_ball"][:, 0] = 0
    data["Short_Reward_discs_court_ball"][:, 1] = 1
    np.savez(tmp_path / "worlds.npz", **data)
    M.render(tmp_path, None, tmp_path / "images", charts_only=True)
    assert not (tmp_path / "videos").exists()
    charts = {}
    for name in ("cadence", "controls"):
        path = tmp_path / "images" / f"{name}.png"
        with Image.open(path) as im:
            assert im.width == 960 and path.stat().st_size < 200000
            charts[name] = np.array(im.convert("RGB"))
    image = charts["cadence"]
    assert (image[227, 140:208].mean(1) < 160).sum() == round(.245*68)  # Tick, court last, ball.
    assert image[227, 140, 2] > image[227, 140, 0]
    assert image[263, 140, 2] < image[263, 140, 0]
    # Last block on Discs, tested on the court. The seeds must stay separate.
    image = charts["controls"]
    assert (image[510, 340:424].mean(1) < 160).sum() == 0
    assert (image[510, 434:518].mean(1) < 160).sum() == 84


def test_replay_verifies_errors_and_reuses_only_the_original_batches_needed(tmp_path, monkeypatch):
    e = np.repeat(np.arange(3), 3)
    s = np.tile([130, 180, 220], 3)
    x = np.zeros((3, 260, 64, 64), dtype=np.uint8)
    exam = SimpleNamespace(S=64, regular=lambda: (e, s), frames=x)
    frames = np.broadcast_to(np.arange(1, 10, dtype=np.uint8)[:, None, None, None], (9, 32, 64, 64))
    calls = []

    def dream(model, recording, copies, starts, horizon, warm):
        assert recording is exam and horizon == 32 and warm == 64
        idx = copies[0]
        calls.append(idx)
        np.testing.assert_array_equal(copies, [idx]*3)
        np.testing.assert_array_equal(starts, [130, 180, 220])
        return frames[idx*3:idx*3+3], None

    monkeypatch.setattr(M.W, "dreams", dream)
    path, meta = tmp_path / "trial", {"batch": 3}
    raw = dict(e=e, s=s, ticks=[8, 16, 32], sq=np.repeat((np.arange(1, 10)**2*4096)[:, None], 3, axis=1))
    M.E.save(path, raw, meta)
    take = [8, 1, 6, 0]
    args = None, exam, e[take], s[take], path, meta
    np.testing.assert_array_equal(M.replay(*args), frames[take])
    assert calls == [0, 2]
    raw["sq"][8, 1] += 1
    M.E.save(path, raw, meta)
    with pytest.raises(AssertionError):
        M.replay(*args)
    path.with_suffix(".npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Incomplete"):
        M.replay(*args)


def test_movie_uses_the_earlier_tick_for_each_block_length_and_checks_recording(tmp_path, monkeypatch):
    marks = {"discs": {n: "test" for n in M.E.EXAMS}}
    exam = SimpleNamespace(seed=1001)
    monkeypatch.setattr(M.E, "fingerprint", lambda exam: "test")
    monkeypatch.setattr(M, "scenes", lambda exam: ([0], [200], ["Example"]))
    closed = []
    expected = {"Tick": 239999, "Short": 238000, "Long": 220000}

    def adapter(out, arm, seed, view, step):
        return SimpleNamespace(key=(arm, seed, view, step), close=lambda: closed.append(step))

    def replay(model, exam, e, s, path, meta):
        arm, seed, view, step = model.key
        assert seed == 1 and meta["seed"] == 1001 and meta["exam"] == "work"
        assert meta["domain"] == "discs" and meta["cycle"] == 240000
        assert step == (expected[arm] if meta["last"] == "court" else 240000)
        assert path.name == f"{arm}_s1_{view}_{step}"
        return np.array([step])

    monkeypatch.setattr(M.A, "adapter", adapter)
    monkeypatch.setattr(M, "replay", replay)
    *_, forecasts = M.predictions(tmp_path, "discs", exam, marks)
    assert len(closed) == 10
    assert list(forecasts) == [("Tick", "Live"), ("Short", "Live"), ("Short", "H7000"),
                               ("Long", "Live"), ("Long", "H7000")]
    for (arm, _), pair in forecasts.items():
        np.testing.assert_array_equal(pair[:, 0], [expected[arm], 240000])
    marks["discs"]["work"] = "other"
    with pytest.raises(ValueError, match="recording"):
        M.predictions(tmp_path, "discs", exam, marks)


def test_movie_matches_phases_frame_for_frame_and_holds_at_primary_horizon():
    truth = np.broadcast_to(np.arange(240, dtype=np.uint8)[None, :, None, None], (1, 240, 64, 64))
    exam = SimpleNamespace(kind="breakout", seed=1001, S=64, frames=truth, state={"live": np.zeros((1, 240), bool)})
    predictions = {}
    for i, key in enumerate(M.MOVIE):
        values = 100*np.arange(2)[:, None] + 10*i + np.arange(1, 33)
        predictions[key] = np.broadcast_to(values.astype(np.uint8)[:, None, :, None, None], (2, 1, 32, 64, 64))
    stream = M.movie(exam, "court", [0], [200], ["Paddle hit by +16"], predictions)
    ticks = [*range(-23, 1), *([0]*4), *range(1, 17), *([16]*8), *range(17, 33), *([32]*4)]
    for frame, t in zip(stream, ticks, strict=True):
        assert frame.shape == (656, 1584, 3)
        for row, y in enumerate((110, 396)):
            assert frame[y, 18, 0] == 200+t
            for col in range(5):
                assert frame[y, 280+262*col, 0] == (t + row*100 + col*10 if t > 0 else 200+t)
    assert len(ticks)*8/M.FPS == 48
