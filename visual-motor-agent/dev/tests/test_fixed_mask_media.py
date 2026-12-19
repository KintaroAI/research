"""Task 00211. Check both experiment archives, phases and event-selected examples."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import fixed_mask_media as M


def sample(arm):
    data = dict(ticks=[8, 16, 32], cycles=[160000, 200000, 240000])
    exam, seed, cycle, tick = np.indices((4, 2, 3, 3))
    for j, case in enumerate(("Ordinary", "Alternating", "Split")):
        if case == "Split" and arm != "Split":
            continue
        for last in ("court", "discs"):
            for d, field in (("court", "ball"), ("discs", "food")):
                base = 10*j + 6*(last == "discs") + 4*(d == "court")
                data[f"{case}_Live_{last}_{d}_{field}"] = (base+exam+10*seed+5*cycle+8*tick)/100
    return data


def test_summary_selects_primary_horizon_and_preserves_seed_cycle_and_phase():
    data = sample("Split")
    a = M.series(data, "Split")
    np.testing.assert_allclose(a["Ordinary", "court", "discs"][1], [.195, .245, .295])
    np.testing.assert_allclose(a["Split", "discs", "court"][0], [.395, .445, .495])
    np.testing.assert_allclose(a["Alternating", "discs", "discs"][1], [.355, .405, .455])
    with pytest.raises(AssertionError):
        M.series(dict(data, cycles=[160000, 200000, 238000]), "Split")
    key = "Split_Live_discs_court_ball"
    data[key][0, 0, 1, 1] = np.nan
    with pytest.raises(ValueError, match=key):
        M.series(data, "Split")


@pytest.mark.parametrize("arm", ["Split", "Alternating"])
def test_charts_only_reconstructs_local_per_seed_bars(tmp_path, arm):
    data = sample(arm)
    key = f"{arm}_Live_discs_court_ball"
    data[key][:, 0, :, 1] = [0., .5, 1.]
    data[key][:, 1, :, 1] = 1.
    np.savez(tmp_path / "worlds.npz", **data)
    M.render(tmp_path, arm, None, None, tmp_path / "images", charts_only=True)
    assert not (tmp_path / "videos").exists()
    path = tmp_path / "images/masks.png"
    with Image.open(path) as im:
        assert im.width == 960 and path.stat().st_size <= 200000
        a = np.asarray(im.convert("RGB"))
    stride = 148 if arm == "Split" else 112
    for idx, size in enumerate([42, 0, 42, 84]):
        y = 192+stride*idx+45+36+13
        assert (a[y, 340:424].mean(1) < 160).sum() == size
        assert (a[y, 434:518].mean(1) < 160).sum() == 84
        assert a[y, 434, 0] > a[y, 434, 2]  # Ball after Discs.
        assert a[y, 142, 0] < a[y, 142, 2]  # Ball after Breakout.


def test_movie_uses_separate_archives_and_original_examples(tmp_path, monkeypatch):
    ordinary, split, alternating = [tmp_path / name for name in ("193", "197", "198")]
    roots = {"Ordinary": ordinary, "Split": split, "Alternating": alternating}
    marks = {"court": {key: "hash" for key in M.E.EXAMS}}
    exam = SimpleNamespace(seed=1001)
    starts = np.array([[0, 0, 1, 4], [950, 450, 200, 1325]])
    monkeypatch.setattr(M.E, "fingerprint", lambda _: "hash")
    monkeypatch.setattr(M.C, "scenes", lambda _: (*starts, ["event"]*4))
    closed = []

    def adapter(out, case, seed, step):
        assert out == roots[case] and seed == 1
        return SimpleNamespace(key=(case, step), close=lambda: closed.append((case, step)))

    def replay(model, exam, e, s, path, meta):
        case, step = model.key
        np.testing.assert_array_equal([e, s], starts)
        assert meta["seed"] == 1001 and meta["training_seed"] == 1 and meta["cycle"] == 240000
        assert step == (238000 if meta["last"] == "court" else 240000)
        label = "Short" if case == "Ordinary" else case
        assert path == roots[case] / "exams/court/work" / f"{label}_s1_Live_{step}"
        return np.array([step])

    monkeypatch.setattr(M.A, "adapter", adapter)
    monkeypatch.setattr(M.C, "replay", replay)
    *_, forecasts = M.predictions(roots, "court", exam, marks)
    assert list(forecasts) == list(roots) and len(closed) == 6
    for pair in forecasts.values():
        np.testing.assert_array_equal(pair[:, 0], [238000, 240000])
    starts[1, 0] = 200
    with pytest.raises(ValueError, match="starts"):
        M.predictions(roots, "court", exam, marks)
    with pytest.raises(ValueError, match="--other"):
        M.render(split, "Split", tmp_path, ordinary, tmp_path)


@pytest.mark.parametrize("arm,width", [("Split", 1576), ("Alternating", 1184)])
def test_video_frames_follow_both_last_worlds_and_pause_at_16(arm, width):
    truth = np.broadcast_to(np.arange(240, dtype=np.uint8)[None, :, None, None], (1, 240, 64, 64))
    exam = SimpleNamespace(kind="breakout", seed=1001, S=64, frames=truth, state={"live": np.zeros((1, 240), bool)})
    forecasts = {}
    for i, case in enumerate(M.CASES[arm]):
        values = 100*np.arange(2)[:, None]+10*i+np.arange(1, 33)
        forecasts[case] = np.broadcast_to(values.astype(np.uint8)[:, None, :, None, None], (2, 1, 32, 64, 64))
    stream = M.movie(exam, "court", [0], [200], ["Ball stays on course to +16"], forecasts)
    ticks = [*range(-23, 1), *([0]*4), *range(1, 17), *([16]*8), *range(17, 33), *([32]*4)]
    for frame, t in zip(stream, ticks, strict=True):
        assert frame.shape == (912, width, 3)
        for row, y in enumerate((110, 524)):
            assert frame[y, 18, 0] == 200+t
            for col in range(len(forecasts)):
                expected = t+100*row+10*col if t > 0 else 200+t
                assert frame[y, 408+390*col, 0] == expected
    assert len(ticks)*8/M.C.FPS == 48
