"""Check the two task panels and join saved choices to the correct forecast and seed."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import gate_media as M


@pytest.mark.parametrize("first", ["Court", "Discs"])
def test_chart_uses_all_ages_and_distinguishes_hits_from_selection(first, tmp_path):
    data = dict(steps=[2000, 5000, 10000, 15000, 20000], ticks=[8, 16, 32, 64, 100], switch=120000)
    exam, seed, age, horizon = np.indices((4, 2, 5, 5))
    for d, target in (("court", "ball"), ("discs", "food")):
        for arm in ("Decay", "Constant"):
            prefix = f"{first}_{d}_{arm}_"
            for i, view in enumerate(("Ordinary", "Slow", "Combined", "Gate")):
                data[prefix+view+"_"+target] = (exam+10*seed+2*age+4*horizon+6*i)/100
            data[prefix+"Gate_fast"] = age[..., 0]/4
    scores = M.series(data, first)
    np.testing.assert_allclose(scores["court", "Decay", "Gate"][0], .235 + .02*np.arange(5))
    np.testing.assert_allclose(scores["discs", "Constant", "Slow"][1], .215 + .02*np.arange(5))
    np.testing.assert_array_equal(scores["court", "Decay", "choice"].mean(0), np.arange(5)/4)
    target = tmp_path / f"{first}.png"
    M.chart(data, first, target)
    with Image.open(target) as im:
        assert im.width == 960 and target.stat().st_size < 200000
    data[f"{first}_court_Decay_Gate_fast"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Gate_fast"):
        M.series(data, first)


def test_selections_use_exact_copy_and_tick_and_check_ties(tmp_path, monkeypatch):
    e = np.repeat(np.arange(16), 16)
    s = np.tile(np.arange(200, 2076, 125), 16)
    marks = {"court": {name: name for name in M.E.EXAMS}}
    monkeypatch.setattr(M.E, "fingerprint", lambda exam: exam)
    args = tmp_path, "Discs", "court"
    wanted = [154, 0, 16, 4]
    expected = {}
    for i, arm in enumerate(("Decay", "Constant")):
        for seed in (1, 2):
            path, meta = next((p, m) for p, m in M.G.records(*args, arm, seed, 20000, marks)
                              if m["exam"] == "spare3001")
            slow = np.full(256, 100, np.int64)
            combined = slow+1
            combined[wanted[i*2+seed-1]] -= seed  # Equal errors choose combined.
            raw = dict(e=e, s=s, slow_sq=slow, combined_sq=combined, fast=combined <= slow)
            M.E.save(path, raw, meta)
            expected[arm, seed] = np.arange(4) == i*2+seed-1
    rows = e[wanted], s[wanted]
    selected = M.choices(*args, "spare3001", *rows, marks)
    for key, value in expected.items():
        np.testing.assert_array_equal(selected[key], value)
    with pytest.raises(ValueError, match="recording"):
        M.choices(*args, "different", *rows, marks)
    with pytest.raises(ValueError, match="regular starts"):
        M.choices(*args, "spare3001", rows[0], rows[1]+1, marks)
    M.E.save(path, dict(raw, fast=~raw["fast"]), meta)
    with pytest.raises(ValueError):
        M.choices(*args, "spare3001", *rows, marks)


def test_movie_locks_one_predictor_per_seed_and_shows_choice_only_after_history():
    selected = {("Decay", 1): [True], ("Decay", 2): [False], ("Constant", 1): [False], ("Constant", 2): [True]}
    predictions = {}
    for i, source in enumerate(("Ordinary", "Before", "Decay", "Slow", "Constant")):
        for seed in (1, 2):
            values = (i*30 + seed + np.arange(100)).astype(np.uint8)
            predictions[source, seed] = np.broadcast_to(values[None, :, None, None], (1, 100, 64, 64))
    cols = M.columns(predictions, selected, 0)
    assert [name for name, _ in cols] == ["Ordinary", "Decay slow", "Decay combined", "Decay gate",
                                         "Constant slow", "Constant combined", "Constant gate"]
    for name, pair in cols:
        assert M.V.font(12).getlength(name+" (watching)") < M.SCALE*64
    np.testing.assert_array_equal(cols[3][1], np.stack((predictions["Decay", 1][0], predictions["Before", 2][0])))
    np.testing.assert_array_equal(cols[6][1], np.stack((predictions["Slow", 1][0], predictions["Constant", 2][0])))
    exam = SimpleNamespace(kind="breakout", S=64, frames=np.zeros((1, 301, 64, 64), np.uint8),
                           state={"live": np.zeros((1, 301), bool)})
    frames = M.movie(exam, "Discs", "court", [0], [200], ["Test"], predictions, selected)
    for k, frame in enumerate(frames):
        if k == 0:
            assert frame.shape == (528, 1600, 3)
            before = frame[76:100, 800:992].copy()
        elif k == 24:
            checking = frame[76:100, 800:992].copy()
            assert not np.array_equal(before, checking)
        elif k == 32:
            assert not np.array_equal(frame[76:100, 800:992], checking)
            assert not np.array_equal(frame[76:100, 800:992], frame[298:322, 800:992])
        elif k == 38:
            assert frame[110, 810, 0] == 61 and frame[332, 810, 0] == 32
        elif k == 143:
            assert frame[110, 810, 0] == 160 and frame[332, 810, 0] == 131
    assert k == 143
