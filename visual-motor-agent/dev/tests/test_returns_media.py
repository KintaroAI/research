"""Synthetic phase, age, seed, example and movie checks for task 00210."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import returns_media as M


def sample():
    data = dict(ticks=[8, 16, 32])
    early = (160000, 200000, 240000)
    for i, arm in enumerate(("Return", "B100", "B250", "B500", "B1000", "Feedback")):
        cycles = early+(480000, 720000, 920000, 960000, 1000000) if arm == "Return" else early
        data[f"cycles_{arm}"] = cycles
        exam, seed, cycle, tick = np.indices((4, 2, len(cycles), 3))
        for j, view in enumerate(M.views(arm)):
            for last in ("court", "discs"):
                for d, field in (("court", "ball"), ("discs", "food")):
                    base = 4*i + 5*j + 4*(last == "discs") + 8*(d == "court")
                    data[f"{arm}_{view}_{last}_{d}_{field}"] = (base+exam+10*seed+5*cycle+3*tick)/100
    return data


def test_series_preserves_seeds_cycles_and_phases_at_plus_16():
    data = sample()
    scores = M.series(data)
    np.testing.assert_allclose(scores["Return", "H7000", "discs", "court"][1],
                               [.515, .565, .615, .665, .715, .765, .815, .865])
    np.testing.assert_allclose(scores["Feedback", "H3000", "court", "discs"][0], [.295, .345, .395])
    np.testing.assert_allclose(scores["B250", "Live", "court", "court"][0], [.205, .255, .305])
    with pytest.raises(AssertionError):
        M.series(dict(data, cycles_B500=[140000, 200000, 240000]))
    key = "Return_H2000_discs_court_ball"
    data[key][0, 0, 7, 1] = np.nan
    with pytest.raises(ValueError, match=key):
        M.series(data)


def test_chart_reproduction_and_early_late_alignment(tmp_path):
    data = sample()
    key = "Return_H7000_discs_court_ball"
    data[key][:, :, :3, 1] = .25
    data[key][:, :, 3:5, 1] = 1
    data[key][:, :, 5:, 1] = .75
    np.savez(tmp_path / "worlds.npz", **data)
    M.render(tmp_path, None, tmp_path / "images", charts_only=True)
    assert not (tmp_path / "videos").exists()
    for name in ("trajectory", "returns"):
        path = tmp_path / "images" / f"{name}.png"
        with Image.open(path) as im:
            assert im.width == 960 and path.stat().st_size < 200000
            image = np.asarray(im.convert("RGB"))
    for group, share in ((4, .25), (6, .75)):
        # The mid-run pair must stay out of both three-cycle means.
        row = image[170+group*102+42+34+13, 464:522]
        assert (row.mean(1) < 160).sum() == round(58*share)
        assert row[0, 0] > row[0, 2]


def test_first_four_regular_starts_and_paired_steps(tmp_path, monkeypatch):
    marks = {"discs": {name: "hash" for name in M.E.EXAMS}}
    exam = SimpleNamespace(seed=1001, regular=lambda: (np.repeat([0, 1], 6), np.tile(np.arange(200, 950, 125), 2)))
    monkeypatch.setattr(M.E, "fingerprint", lambda exam: "hash")
    closed = []

    def adapter(out, arm, seed, view, step):
        return SimpleNamespace(key=(arm, seed, view, step), close=lambda: closed.append(step))

    def replay(model, exam, e, s, path, meta):
        arm, seed, view, step = model.key
        assert seed == 1 and meta["seed"] == 1001 and meta["exam"] == "work"
        assert meta["domain"] == "discs" and meta["step"] == step
        assert path.name == f"{arm}_s1_{view}_{step}"
        np.testing.assert_array_equal(e, [0]*4)
        np.testing.assert_array_equal(s, [200, 325, 450, 575])
        return np.array([step])

    monkeypatch.setattr(M.A, "adapter", adapter)
    monkeypatch.setattr(M.C, "replay", replay)
    *_, forecasts = M.predictions(tmp_path, "discs", exam, marks)
    assert len(closed) == 12
    assert list(forecasts) == [("Return", "Live", 240000), ("Return", "Live", 1000000),
                               ("Return", "H7000", 240000), ("Return", "H7000", 1000000),
                               ("B100", "Live", 240000), ("Feedback", "Live", 240000)]
    for (arm, _, cycle), pair in forecasts.items():
        np.testing.assert_array_equal(pair[:, 0], [cycle-(100 if arm == "B100" else 2000), cycle])
    marks["discs"]["work"] = "mismatch"
    with pytest.raises(ValueError, match="recording"):
        M.predictions(tmp_path, "discs", exam, marks)


def test_frame_alignment_and_plus_16_pause():
    truth = np.broadcast_to(np.arange(240, dtype=np.uint8)[None, :, None, None], (1, 240, 64, 64))
    exam = SimpleNamespace(kind="breakout", seed=1001, S=64, frames=truth, state={"live": np.zeros((1, 240), bool)})
    forecasts = {}
    for i, key in enumerate(M.MOVIE):
        values = 100*np.arange(2)[:, None] + 10*i + np.arange(1, 33)
        forecasts[key] = np.broadcast_to(values.astype(np.uint8)[:, None, :, None, None], (2, 1, 32, 64, 64))
    stream = M.movie(exam, "court", [0], [200], forecasts)
    ticks = [*range(-23, 1), *([0]*4), *range(1, 17), *([16]*8), *range(17, 33), *([32]*4)]
    for frame, t in zip(stream, ticks, strict=True):
        assert frame.shape == (656, 1848, 3)
        for row, y in enumerate((110, 396)):
            assert frame[y, 18, 0] == 200+t
            for col in range(6):
                assert frame[y, 280+262*col, 0] == (t + row*100 + col*10 if t > 0 else 200+t)
    assert len(ticks)*8/M.C.FPS == 48
