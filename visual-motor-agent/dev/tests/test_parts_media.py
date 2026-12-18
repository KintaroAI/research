"""Check the matched component forecasts, storage labels and chart axes."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import parts_media as M


def sample():
    data = dict(steps=[2000, 20000], ticks=[8, 16, 32, 64, 100])
    exam, seed, age, tick = np.indices((4, 2, 2, 5))
    decisions = {}
    for first in ("Court", "Discs"):
        decisions[first] = {}
        for i, mask in enumerate(M.P.MASKS):
            extra = sum(v for v, flag in zip((15, 63, 22), mask, strict=True) if flag == "F")
            decisions[first][mask] = {"extra": extra}
            for domain, field in (("court", "ball"), ("discs", "food")):
                base = 6*i + 5*(first == "Discs") + 3*(domain == "court")
                values = base + exam + 4*seed + 7*(mask != "FFF")*age + 8*tick
                data[f"{first}_{mask}_{domain}_{field}"] = values / 100
    return data, decisions


def test_chart_uses_parameter_shares_and_keeps_age_and_direction_separate(tmp_path):
    data, decisions = sample()
    shares = M.storage(decisions)
    assert shares == dict(FFF=1, FUU=.15, UFU=.63, UUF=.22, FFU=.78, FUF=.37, UFF=.85, UUU=0)
    scores = M.series(data)
    np.testing.assert_allclose(scores["Court", "FFF", "court"], [.145, .145])
    np.testing.assert_allclose(scores["Discs", "UFU", "court"], [.315, .385])
    np.testing.assert_allclose(scores["Court", "UUU", "discs"], [.535, .605])
    np.savez(tmp_path / "worlds.npz", **data)
    (tmp_path / "decisions.json").write_text(json.dumps(decisions))
    M.render(tmp_path, None, None, tmp_path / "images", charts_only=True)
    assert not (tmp_path / "videos").exists()
    path = tmp_path / "images" / "parts.png"
    with Image.open(path) as im:
        assert im.width == 960 and path.stat().st_size < 200000
        rgb = np.array(im.convert("RGB"))
    # Court first, FFF, old at 2k. Discs first, UFU, new at 20k.
    assert (rgb[207, 321:385].mean(1) < 160).sum() == round(.145*64)
    assert (rgb[301, 865:929].mean(1) < 160).sum() == round(.385*64)
    assert rgb[207, 321, 2] > rgb[207, 321, 0] and rgb[301, 865, 2] < rgb[301, 865, 0]
    assert M.restoration("FUF") == "Encoder + decoder"
    assert M.restoration("UFU") == "Predictor"


def test_rejects_inconsistent_storage_and_invalid_references():
    data, decisions = sample()
    decisions["Court"]["FUF"]["extra"] += 1
    with pytest.raises(ValueError, match="sizes"):
        M.storage(decisions)
    decisions["Discs"]["FUF"]["extra"] += 1
    with pytest.raises(ValueError, match="FUF"):
        M.storage(decisions)
    data["Court_FFF_court_ball"][0, 0, 1, 1] += .1
    with pytest.raises(AssertionError, match="FFF"):
        M.series(data)
    data["Court_FFF_court_ball"][1, 0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="FFF"):
        M.series(data)


def test_replay_checks_full_horizon_before_showing_the_first_32_ticks(tmp_path, monkeypatch):
    e = np.repeat(np.arange(3), 2)
    s = np.tile([120, 150], 3)
    exam = SimpleNamespace(S=4, regular=lambda: (e, s), frames=np.zeros((3, 252, 4, 4), np.uint8))
    frames = np.broadcast_to(np.arange(1, 7, dtype=np.uint8)[:, None, None, None], (6, 100, 4, 4))
    calls = []

    def dreams(model, recording, copies, starts, horizon, warm):
        assert recording is exam and horizon == 100 and warm == 64
        index = copies[0]
        calls.append(index)
        np.testing.assert_array_equal(copies, [index]*2)
        np.testing.assert_array_equal(starts, [120, 150])
        return frames[2*index:2*index+2], None

    monkeypatch.setattr(M.W, "dreams", dreams)
    path, meta = tmp_path / "forecast", {"batch": 2}
    raw = dict(e=e, s=s, ticks=[8, 16, 32, 64, 100], sq=np.repeat((np.arange(1, 7)**2*16)[:, None], 5, axis=1))
    M.E.save(path, raw, meta)
    take = [5, 0, 4]
    args = None, exam, e[take], s[take], path, meta
    np.testing.assert_array_equal(M.replay(*args), frames[take, :32])
    assert calls == [0, 2]
    raw["sq"][5, 4] += 1
    M.E.save(path, raw, meta)
    with pytest.raises(AssertionError):
        M.replay(*args)
    path.with_suffix(".npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Incomplete"):
        M.replay(*args)


def test_movie_pairs_work_recording_with_the_correct_masks_and_old_sources(tmp_path, monkeypatch):
    out, previous = tmp_path / "194", tmp_path / "190"
    marks = {"court": {key: key for key in M.E.EXAMS}}
    exam = SimpleNamespace(seed=1001)
    closed = []
    monkeypatch.setattr(M.E, "fingerprint", lambda exam: "work")
    monkeypatch.setattr(M, "scenes", lambda exam: ([0], [950], ["Example"]))

    def sources(folder, first, seed, step):
        assert folder == previous and seed == 1 and step == 20000
        return [first+"0", first+"20"]

    def adapter(folder, first, mask, seed, step):
        assert folder == previous and seed == 1 and step == 20000
        return SimpleNamespace(key=(first, mask), close=lambda: closed.append((first, mask)))

    def replay(model, recording, e, s, path, meta):
        first, mask = model.key
        assert recording is exam and meta["exam"] == "work" and meta["seed"] == 1001
        assert meta["first"] == first and meta["training_seed"] == 1 and meta["domain"] == "court"
        if mask in ("FFF", "UUU"):
            arm, age = ("Before", 0) if mask == "FFF" else ("Ordinary", 20000)
            assert path.is_relative_to(previous) and path.name == f"{first}_{arm}_s1_{age}"
        else:
            assert meta["weights"] == [first+"0", first+"20"]
            assert path.is_relative_to(out) and path.name == f"{first}_{mask}_s1_20000"
        return model.key

    monkeypatch.setattr(M.P, "sources", sources)
    monkeypatch.setattr(M.P, "adapter", adapter)
    monkeypatch.setattr(M, "replay", replay)
    *_, forecasts = M.predictions(out, previous, "court", exam, marks)
    assert M.MOVIE == ("FFF", "FUU", "UFU", "UUF", "UUU")
    assert len(closed) == 10 and set(closed) == set(forecasts)
    assert all(key == pair for key, pair in forecasts.items())
    marks["court"]["work"] = "different"
    with pytest.raises(ValueError, match="recording"):
        M.predictions(out, previous, "court", exam, marks)


def test_movie_timing_order_and_column_positions():
    truth = np.broadcast_to(np.arange(240, dtype=np.uint8)[None, :, None, None], (1, 240, 64, 64))
    exam = SimpleNamespace(kind="breakout", seed=1001, S=64, frames=truth, state={"live": np.zeros((1, 240), bool)})
    forecasts = {}
    for i, mask in enumerate(M.MOVIE):
        assert M.V.font(12).getlength(f"{mask} · {M.labels(mask)} (watching)") < 256
        for j, first in enumerate(("Court", "Discs")):
            values = j*100 + i*10 + np.arange(1, 33, dtype=np.uint8)
            forecasts[first, mask] = np.broadcast_to(values[None, :, None, None], (1, 32, 64, 64))
    stream = M.movie(exam, "court", [0], [200], ["Paddle hit by +16"], forecasts)
    ticks = [*range(-23, 1), *([0]*4), *range(1, 17), *([16]*8), *range(17, 33), *([32]*4)]
    for frame, t in zip(stream, ticks, strict=True):
        assert frame.shape == (656, 1584, 3)
        for row, y in enumerate((110, 396)):
            assert frame[y, 18, 0] == 200+t
            for col in range(5):
                expected = t + 100*row + 10*col if t > 0 else 200+t
                assert frame[y, 280+262*col, 0] == expected
    assert len(ticks)*8/M.FPS == 48
