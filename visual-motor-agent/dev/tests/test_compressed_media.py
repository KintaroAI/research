"""Synthetic checks of payload comparisons, saved choices and row alignment."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import compressed_media as M


def sample():
    data = dict(ticks=[8, 16, 32, 64, 100], sizes=np.array([6400, 3200, 900, 900, 1700, 1700]))
    exam, seed, tick = np.indices((4, 2, 5))
    for i, first in enumerate(("Court", "Discs")):
        for j, fmt in enumerate(("Full", "Half", "Old4", "Diff4", "Old8", "Diff8")):
            for d, target in (("court", "ball"), ("discs", "food")):
                prefix = f"{first}_{fmt}_{d}_"
                hit = 35 + exam + 2*seed + 4*tick + i*10 + 5*(d == "court")
                data[prefix+"Raw_"+target] = (hit-12-j)/100
                data[prefix+"Gate_"+target] = hit/100
                data[prefix+"Gate_n"] = np.full(hit.shape, 100)
                data[prefix+"fast"] = (exam[..., 0]+seed[..., 0])/4
    data["Court_Old4_discs_Gate_food"][3, 1, 1] -= .04
    data["Discs_Diff4_court_Gate_ball"][3, 0, 1] -= .03
    return data


def test_chart_uses_the_largest_paired_drop_and_the_average_accuracy(tmp_path):
    data = sample()
    rows, storage, verdict = M.series(data)
    np.testing.assert_allclose(rows["Court", "Full", "court"], [.345, .465, .5])
    np.testing.assert_allclose(rows["Court", "Old4", "discs"], [.275, .41, .5])
    assert storage["Full"] == 1 and storage["Old4"] == storage["Diff4"] == 900/6400
    assert verdict["Court"]["Old4"]["worst_pp"] == 4 and not verdict["Court"]["Old4"]["pass"]
    assert verdict["Discs"]["Diff4"]["worst_pp"] == 3 and verdict["Discs"]["Diff4"]["pass"]
    assert verdict["smallest"] == ["Diff4"]
    np.savez(tmp_path / "worlds.npz", **data)
    M.render(tmp_path, None, None, None, tmp_path / "images", charts_only=True)
    assert not (tmp_path / "videos").exists()
    path = tmp_path / "images" / "compressed.png"
    with Image.open(path) as im:
        assert im.width == 960 and path.stat().st_size < 200000
        rgb = np.array(im.convert("RGB"))
    assert (rgb[178, 182:250].mean(1) < 160).sum() == round(.345*68)
    assert (rgb[178, 264:332].mean(1) < 160).sum() == round(.465*68)
    assert (rgb[178, 351:449].mean(1) < 160).sum() == 49


def test_chart_rejects_invalid_payload_and_selection_data():
    data = sample()
    with pytest.raises(ValueError, match="sizes"):
        M.series(dict(data, sizes=[3, 2, 0]))
    with pytest.raises(AssertionError):
        M.series(dict(data, ticks=[16, 8, 32, 64, 100]))
    data["Discs_Half_discs_fast"][0, 1] = np.nan
    with pytest.raises(ValueError, match="fast"):
        M.series(data)


def test_choices_follow_the_exact_start_and_share_the_current_forecast(tmp_path):
    out, previous, gates = [tmp_path / name for name in ("195", "190", "192")]
    marks = {"court": {name: name for name in M.E.EXAMS}}
    wanted = np.array([6, 2, 16, 73, 0, 22])
    e = np.repeat(np.arange(16), 16)
    s = np.tile(np.arange(200, 2076, 125), 16)
    current = np.full(256, 100, np.int64)
    for i, fmt in enumerate(M.T.FORMATS):
        if fmt != "Full":
            payload = M.P.payload(out, "Court", fmt, 1)
            payload.parent.mkdir(parents=True, exist_ok=True)
            payload.write_bytes(b"synthetic payload")
        decision, _, original, _, _ = next(M.P.records(out, previous, gates, "Court", fmt, 1, "court", marks))
        path, meta = decision if i else original
        slow = current-1
        slow[wanted[i]] += 1     # Ties select Ordinary.
        raw = dict(e=e, s=s, slow_sq=slow, combined_sq=current, fast=current <= slow)
        M.E.save(path, raw, meta)
    args = out, previous, gates, "Court", "court", marks, wanted
    choices, records = M.selections(*args)
    for i, fmt in enumerate(M.T.FORMATS):
        np.testing.assert_equal(choices[fmt], np.arange(6) == i)
    assert records["Full"][0] == previous / "exams/court/work/Court_Before_s1_0"
    assert records["Current"][0] == previous / "exams/court/work/Court_Ordinary_s1_20000"
    assert records["Diff8"][0] == out / "exams/court/work/Court_Diff8_s1"
    M.E.save(path, dict(raw, combined_sq=current+1, slow_sq=slow+1), meta)
    with pytest.raises(AssertionError, match="Ordinary errors differ"):
        M.selections(*args)


def test_replay_preserves_original_batch_size_and_checks_even_the_unshown_horizons(tmp_path, monkeypatch):
    e = np.repeat(np.arange(16), 16)
    s = np.tile(np.arange(200, 2076, 125), 16)
    exam = SimpleNamespace(S=2, regular=lambda: (e, s), frames=np.zeros((16, 2200, 2, 2), np.uint8))
    path, meta = tmp_path / "images", {"batch": 64}
    sq = np.repeat((np.arange(256)**2*4)[:, None], 5, axis=1)
    raw = dict(e=e, s=s, ticks=[8, 16, 32, 64, 100], sq=sq)
    M.E.save(path, raw, meta)
    calls = []

    def dreams(model, recording, copies, starts, h, warm):
        assert recording is exam and len(starts) == 64 and h == 100 and warm == 64
        calls.append(copies[0])
        values = (16*copies + (starts-200)//125).astype(np.uint8)
        return np.broadcast_to(values[:, None, None, None], (64, 100, 2, 2)), None

    monkeypatch.setattr(M.W, "dreams", dreams)
    idx = np.array([165, 11, 144])
    preds = M.replay(None, exam, idx, (path, meta))
    assert calls == [0, 8] and preds.shape == (3, 32, 2, 2)
    np.testing.assert_array_equal(preds[:, 31, 0, 0], idx)
    raw["sq"][165, 4] += 1
    M.E.save(path, raw, meta)
    with pytest.raises(AssertionError):
        M.replay(None, exam, idx, (path, meta))


def test_forecasts_select_complete_clips_and_reuse_one_continuation_per_order(monkeypatch):
    e, s = np.array([0, 1, 2]), np.array([200, 325, 200])
    exam = SimpleNamespace(seed=1001, S=2, regular=lambda: (e, s))
    marks = {"court": {"work": "same"}}
    made = []
    monkeypatch.setattr(M.E, "fingerprint", lambda exam: "same")
    monkeypatch.setattr(M, "scenes", lambda exam: (e[::-1], s[::-1], ["a", "b", "c"]))
    monkeypatch.setattr(M.P, "sources", lambda *args: None)

    def selections(out, previous, gates, first, domain, marks, indices):
        np.testing.assert_array_equal(indices, [2, 1, 0])
        use = {fmt: (np.arange(3) < i) for i, fmt in enumerate(M.T.FORMATS)}
        return use, {key: (first, key) for key in (*M.T.FORMATS, "Current")}

    def adapter(first, fmt, seed, step):
        assert seed == 1 and step == 20000
        made.append((first, fmt))
        return SimpleNamespace(key=(first, fmt), close=lambda: None)

    def replay(model, exam, indices, record):
        assert model.key == record
        offset = 100 if record[1] == "Current" else 0
        value = indices[:, None]+np.arange(32)+offset
        return np.broadcast_to(value[:, :, None, None], (len(indices), 32, 2, 2))

    monkeypatch.setattr(M, "selections", selections)
    monkeypatch.setattr(M, "replay", replay)
    monkeypatch.setattr(M.A, "adapter", lambda p, f, a, s, t: adapter(f, "Current", s, t))
    monkeypatch.setattr(M.P, "adapter", lambda o, p, f, fmt, s: adapter(f, fmt, s, 20000))
    *_, clips, use = M.predictions(None, None, None, "court", exam, marks)
    for first in ("Court", "Discs"):
        assert made.count((first, "Current")) == 1 and (first, "Diff8") not in made
        for fmt in M.T.FORMATS:
            expected = np.arange(2, -1, -1) + use[first, fmt]*100
            np.testing.assert_array_equal(clips[first, fmt][:, :, 0, 0], expected[:, None]+np.arange(32))
    marks["court"]["work"] = "other"
    with pytest.raises(ValueError, match="recording"):
        M.predictions(None, None, None, "court", exam, marks)


@pytest.mark.parametrize("domain", ["court", "discs"])
def test_movie_places_old_skill_first_and_hides_selection_until_after_check(domain):
    truth = np.broadcast_to(np.arange(240, dtype=np.uint8)[None, :, None, None], (1, 240, 64, 64))
    exam = SimpleNamespace(kind="breakout", seed=1001, S=64, frames=truth, state={"live": np.zeros((1, 240), bool)})
    forecasts, selected = {}, {}
    for j, first in enumerate(("Court", "Discs")):
        for i, fmt in enumerate(M.T.FORMATS):
            values = j*100 + i*10 + np.arange(1, 33, dtype=np.uint8)
            forecasts[first, fmt] = np.broadcast_to(values[None, :, None, None], (1, 32, 64, 64))
            selected[first, fmt] = [j == 1]
    stream = M.movie(exam, domain, [0], [200], ["Example"], forecasts, selected)
    ticks = [*range(-31, 1), *([0]*4), *range(1, 33), *([32]*4)]
    for n, (frame, t) in enumerate(zip(stream, ticks, strict=True)):
        assert frame.shape == (656, 1848, 3)
        if n == 0:
            before = frame[76:100, 270:526].copy()
        if n == 24:
            checking = frame[76:100, 270:526].copy()
            assert not np.array_equal(checking, before)
        if n < 32:
            assert np.array_equal(frame[76:100, 270:526], before if n < 24 else checking)
        else:
            assert not np.array_equal(frame[76:100, 270:526], frame[362:386, 270:526])
        for row, y in enumerate((110, 396)):
            first_index = row if domain == "court" else 1-row
            for col in range(6):
                v = t + 100*first_index + 10*col if t > 0 else 200+t
                assert frame[y, 280+262*col, 0] == v
    assert len(ticks)*8/M.FPS == 48
