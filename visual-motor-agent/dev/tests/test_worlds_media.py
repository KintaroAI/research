"""Task 00184. Exposure matching, the pre-switch court score and scene pairing."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import worlds_media as M


def test_series_and_court_reference(tmp_path, monkeypatch):
    summary = dict(steps=np.arange(140000, 240001, 20000), separate_steps=np.arange(70000, 120001, 10000),
                   ticks=[8, 16, 32, 64, 100])
    exam, seed, step, tick = np.indices((4, 2, 6, 5))
    scores = (exam + seed * 9 + step + tick) / 32
    for i, arm in enumerate(("Separate", "Mixed", "Sequence")):
        summary[f"court_{arm}_ball"] = scores + .1 * i
        summary[f"discs_{arm}_food"] = scores
    data = M.series(summary)
    np.testing.assert_allclose(data["discs", "Mixed"][0, :, 1], (1.5 + np.arange(6) + 1) / 32)
    with pytest.raises(ValueError):
        M.series(dict(summary, court_Separate_ball=scores[:, :, :-1]))
    with pytest.raises(AssertionError):
        M.series(dict(summary, separate_steps=summary["steps"]))

    save = M.R.save

    def verify(fig, path):
        for j, ax in enumerate(fig.axes):
            h, seed = divmod(j, 2)
            sequence, mixed, switch = ax.lines
            np.testing.assert_array_equal(sequence.get_xdata(), np.arange(120, 241, 20))
            np.testing.assert_array_equal(mixed.get_xdata(), np.arange(140, 241, 20))
            before = (1.5 + seed * 9 + 5 + h) / 32
            assert sequence.get_ydata()[0] == before
            np.testing.assert_array_equal(switch.get_ydata(), [before, before])
            np.testing.assert_allclose(sequence.get_ydata()[1:], data["court", "Sequence"][seed, :, h])
        save(fig, path)

    monkeypatch.setattr(M.R, "save", verify)
    M.court_chart(data, tmp_path / "court.png")
    M.scores_image(data, tmp_path / "scores.png")
    for file in ("court.png", "scores.png"):
        with Image.open(tmp_path / file) as im:
            assert im.width <= 960 and (tmp_path / file).stat().st_size <= 200 * 1024


def test_court_uses_two_distinct_flights_and_first_live_hit_and_miss(monkeypatch):
    e, s = np.array([0, 0, 0, 1, 1, 2]), np.array([200, 325, 450, 200, 325, 200])
    state = {name: np.zeros((3, 500), bool) for name in ("hit", "miss", "live")}
    state["live"][e, s] = True
    state["live"][0, 325] = False
    state["miss"][0, 330] = state["miss"][2, 216] = True
    state["hit"][0, 451] = state["hit"][1, 331] = True
    course = np.zeros((2, len(e), 16), bool)
    course[0, [0, 3]] = True
    exam = SimpleNamespace(kind="breakout", regular=lambda: (e, s), state=state)
    monkeypatch.setattr(M.W, "on_course", lambda *args: (None, course, None, ["ball", "paddle"]))
    worlds, starts, _ = M.scenes(exam)
    assert list(zip(worlds, starts)) == [(0, 200), (0, 450), (1, 200), (2, 200)]


@pytest.mark.parametrize("domain", ["discs", "court"])
def test_movie_uses_equal_exposure_in_both_worlds(domain, tmp_path, monkeypatch):
    out, discs = tmp_path / "joint", tmp_path / "historical"

    def load(run, step, device):
        assert device == "cpu"
        return SimpleNamespace(key=(run, step), close=lambda: None)

    def dreams(model, exam, e, s, horizon):
        assert horizon == 100
        return np.array([(*model.key, world, start) for world, start in zip(e, s)], dtype=object), None

    def capture(exam, e, s, columns, real, hold, **kwargs):
        assert real == 24 and hold == 10
        yield e, s, columns

    monkeypatch.setattr(M.L, "Latent", load)
    monkeypatch.setattr(M.W, "dreams", dreams)
    monkeypatch.setattr(M.V, "frames", capture)
    e, s = [0, 0, 1, 1], [200, 1075, 200, 325]
    preds = M.predictions(out, discs, domain, None, e, s)
    clips = list(M.movie_frames(None, e, s, ["scene"] * 4, preds))
    assert len(clips) == 4
    baseline = (discs, "Four", 120000) if domain == "discs" else (out, "Sequence", 120000)
    sources = [baseline, (out, "Mixed", 240000), (out, "Sequence", 240000)]
    for (worlds, starts, columns), world, start in zip(clips, e, s):
        assert worlds == [world] * 2 and starts == [start] * 2
        assert [label for label, _ in columns] == ["Separate · 120k", "Mixed · 240k", "Sequence · 240k"]
        for (_, pair), (root, arm, step) in zip(columns, sources):
            assert pair.tolist() == [[root / f"{arm}_s{seed}", step, world, start] for seed in (1, 2)]
