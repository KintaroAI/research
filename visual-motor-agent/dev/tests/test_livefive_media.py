"""Check frame alignment and delayed attribution using tiny synthetic movies on CPU."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import five_media
import livefive_media as M


def test_decision_times_and_purity_include_both_window_edges():
    ends, changes, pure = M.timeline(np.repeat(np.array([2, 0, 1], np.uint8), 32), 16)
    np.testing.assert_array_equal(ends, [32, 48, 64, 80, 96])
    np.testing.assert_array_equal(changes[ends-1], [0, 1, 1, 2, 2])
    np.testing.assert_array_equal(np.flatnonzero(pure), [0, 32, 64])
    labels = np.full(48000, 2, np.uint8)
    labels[15] = 0
    ends, _, pure = M.timeline(labels, 16)
    assert not pure[0] and pure[16]
    assert len(ends) == 2999 and (ends[0]-8, ends[-1]-8) == (24, 47992)
    with pytest.raises(ValueError):
        M.timeline(labels, 0)


def test_copy_uses_last_observed_frame_for_all_eight_targets():
    frames = np.arange(96, dtype=np.uint8)[:, None, None]
    ends = np.array([32, 96])
    frames[23] = 255
    example = np.mean((255.-np.arange(24, 32))**2)
    np.testing.assert_allclose(M.pixel_errors(frames, ends)*255**2, [example, 25.5])


def synthetic_frames():
    return np.broadcast_to(np.arange(1, 97, dtype=np.uint8)[:, None, None], (96, 64, 64))


def training(folder, stride):
    ends = np.arange(32, 97, stride)
    chosen = np.arange(1, len(ends)+1, dtype=np.uint8) % 5
    active = np.r_[np.uint8(0), chosen[:-1]]
    writes = np.repeat(chosen, stride)[:65]
    writes[2] = M.SKIP
    scores = np.zeros((len(ends), 5, 2), np.float32)
    live = np.zeros((len(ends), 8, 64, 64), np.uint8)
    live[:, 7] = 200+active[:, None, None]
    for i, t in enumerate(ends):
        target = synthetic_frames()[t-8:t]
        scores[i, active[i], 1] = np.mean(((live[i].astype(float)-target)/255)**2)
    np.save(folder/"live.npy", live)
    arrays = dict(chosen=chosen, active=active, writes=writes, scores=scores)
    np.savez(folder/"training.npz", **arrays)
    return ends, arrays


@pytest.mark.parametrize("stride", [8, 16, 32])
def test_read_and_write_can_differ_on_the_same_tick(tmp_path, stride):
    ends, arrays = training(tmp_path, stride)
    frames = synthetic_frames()
    r = M.trajectory(tmp_path, ends, frames)
    assert r.active[0] == 0 and r.writes[31] == 1 and r.writes[33] == M.SKIP
    np.testing.assert_array_equal(r.writes[ends-1], r.chosen)
    np.testing.assert_allclose(r.errors, arrays["scores"][np.arange(len(ends)), r.active, 1])
    np.testing.assert_array_equal(r.switches, np.arange(len(ends)))
    with pytest.raises(ValueError, match="pixel error"):
        M.trajectory(tmp_path, ends, frames[::-1])
    arrays["writes"][12] = 4
    np.savez(tmp_path/"training.npz", **arrays)
    with pytest.raises(ValueError, match="Update"):
        M.trajectory(tmp_path, ends, frames)
    arrays["active"][0] = 4
    np.savez(tmp_path/"training.npz", **arrays)
    with pytest.raises(AssertionError, match="Forecast"):
        M.trajectory(tmp_path, ends, frames)


def test_movie_includes_every_decision_and_places_open_readings_in_order(monkeypatch):
    d = SimpleNamespace(ends=np.array([32, 48, 64, 80, 96]), ticks=(0, 32, 67, 96))
    monkeypatch.setattr(M, "intro", lambda _: "intro")
    monkeypatch.setattr(M, "live", lambda _, i: f"live{i}")
    monkeypatch.setattr(M, "forecast", lambda _, t: f"open{t}")
    pages = list(M.scenes(d, ("chart",), 24))
    assert [p for p, _ in pages] == ["intro", "open0", "live0", "open32", "live1", "live2",
                                     "open67", "live3", "live4", "open96", "chart"]
    assert all(n == 1 for p, n in pages if p.startswith("live"))


def test_archive_reading_and_chart_without_summary(tmp_path, monkeypatch):
    prior = tmp_path/"source"
    prior.mkdir()
    labels = np.repeat(np.array([2, 0, 1], np.uint8), 32)
    np.savez(prior/"stream.npz", labels=labels)
    np.save(prior/"frames.npy", synthetic_frames())
    weights = np.ones((5, 3), np.float32)
    spec = SimpleNamespace(ARMS=("X", "Y"), SAVES=(0, 96), STRIDE=16, MEDIA_RULE="Synthetic",
                           load_weights=lambda *_: weights)
    arrays, counts = {}, {}
    for w in M.WORLD:
        arrays[w+"_loss"] = np.zeros((M.ROWS[w], 2), np.float32)
        arrays[w+"_sample"] = np.zeros((len(five_media.SAMPLES[w]), 8, 64, 64), np.uint8)
        counts[w] = [M.ROWS[w], 0, 0, 0, 0]
    rows = {key:dict(pct=dict.fromkeys(M.METRICS, 50), choice=counts) for key in ("Auto", *M.FORCED)}
    for arm in spec.ARMS:
        folder = tmp_path/arm
        (folder/"forecasts").mkdir(parents=True)
        training(folder, 16)
        for t in spec.SAVES:
            (folder/f"test_{t}.json").write_text(json.dumps(rows))
        np.savez(folder/"forecasts"/(hashlib.sha256(weights[0]).hexdigest()+".npz"), **arrays)
    monkeypatch.setattr(M, "boards", dict)
    d = M.read(tmp_path, prior, spec, 372)
    assert d.runs[0].previews[0]["A"][0] == 0
    assert M.intro(d).image.size == (1920, 1200)
    live = M.live(d, 1).image
    for x, value in zip((134, 365, 596, 827), (40, 48, 201, 201), strict=True):
        assert live.getpixel((x*2, 380)) == (value,)*3
    assert live.getpixel((2*(186+2*50)-28, 382*2)) == M.ImageColor.getrgb(M.SLOTS[2])
    path = tmp_path/"accuracy.png"
    M.chart((M.overview(d), M.accuracy(d), M.specialists(d)), path)
    with Image.open(path) as image:
        assert image.size == (960, 1800) and path.stat().st_size < 200000
