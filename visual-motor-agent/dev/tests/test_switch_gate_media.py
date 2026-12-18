"""Synthetic checks of both training orders, archived choices and movie timing."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import switch_gate_media as M


@pytest.mark.parametrize("first", ["Court", "Discs"])
def test_score_panels_keep_seed_and_choice_separate(first, tmp_path):
    data = dict(steps=[2000, 5000, 10000, 15000, 20000], ticks=[8, 16, 32, 64, 100], switch=120000)
    exam, seed, age, tick = np.indices((4, 2, 5, 5))
    for d, kind in (("court", "ball"), ("discs", "food")):
        for i, view in enumerate(("Frozen", "Ordinary", "Decay", "Gate")):
            data[f"{first}_{d}_{view}_{kind}"] = (exam+20*seed+3*age+8*tick+7*i+(d == "court"))/100
        data[f"{first}_{d}_Gate_fast"] = np.where(seed[..., 0], 1-age[..., 0]/4, age[..., 0]/4)
    scores = M.series(data, first)
    np.testing.assert_allclose(scores["discs", "Gate"][1], .505 + .03*np.arange(5))
    np.testing.assert_allclose(scores["court", "Decay"][0], .245 + .03*np.arange(5))
    np.testing.assert_equal(scores["discs", "choice"], [np.arange(5)/4, 1-np.arange(5)/4])
    target = tmp_path / f"{first}.png"
    M.chart(data, first, target)
    with Image.open(target) as im:
        assert im.width == 960 and target.stat().st_size < 200000
    data[f"{first}_court_Gate_fast"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Gate_fast"):
        M.series(data, first)


def test_choice_records_match_both_sources_at_exact_copy_and_tick(tmp_path, monkeypatch):
    out, gated = tmp_path / "192", tmp_path / "191"
    e = np.repeat(np.arange(16), 16)
    s = np.tile(np.arange(200, 2076, 125), 16)
    wanted = [154, 0, 16, 4]
    monkeypatch.setattr(M.E, "fingerprint", lambda exam: exam)
    marks = {"court": {key: key for key in M.E.EXAMS}}
    args = out, gated, "Discs", "court"
    expected = {}
    for i, (directory, arm) in enumerate(((out, "Ordinary"), (gated, "Decay"))):
        for seed in (1, 2):
            records = M.G.records(directory, "Discs", "court", arm, seed, 20000, marks)
            path, meta = next((p, m) for p, m in records if m["exam"] == "spare3001")
            frozen = np.full(256, 100, np.int64)
            other = frozen+1
            other[wanted[2*i+seed-1]] -= seed  # Seed 1 is a tie.
            raw = dict(e=e, s=s, slow_sq=frozen, combined_sq=other, fast=other <= frozen)
            M.E.save(path, raw, meta)
            expected[arm, seed] = np.arange(4) == 2*i+seed-1
    rows = e[wanted], s[wanted]
    selected = M.choices(*args, "spare3001", *rows, marks)
    for key, value in expected.items():
        np.testing.assert_array_equal(selected[key], value)
    with pytest.raises(ValueError, match="recording"):
        M.choices(*args, "other", *rows, marks)
    with pytest.raises(ValueError, match="regular starts"):
        M.choices(*args, "spare3001", rows[0], rows[1]+1, marks)
    M.E.save(path, dict(raw, slow_sq=frozen+1, combined_sq=other+1), meta)
    with pytest.raises(AssertionError, match="Frozen"):
        M.choices(*args, "spare3001", *rows, marks)


def test_movie_locks_both_choices_after_observations_and_resets_at_next_scene():
    selected = {("Ordinary", 1): [True], ("Ordinary", 2): [False], ("Decay", 1): [False], ("Decay", 2): [True]}
    predictions = {}
    for i, arm in enumerate(("Before", "Ordinary", "Decay")):
        for seed in (1, 2):
            values = (i*50 + seed + np.arange(100)).astype(np.uint8)
            predictions[arm, seed] = np.broadcast_to(values[None, :, None, None], (2, 100, 64, 64))
    columns = M.columns(predictions, selected, 0)
    assert [label for label, _ in columns] == ["Frozen", "Ordinary", "Gate", "Decay gate (vm-00191)"]
    for label, _ in columns:
        assert M.V.font(12).getlength(label+" (watching)") < 256
    np.testing.assert_array_equal(columns[2][1], np.stack((predictions["Ordinary", 1][0], predictions["Before", 2][0])))
    np.testing.assert_array_equal(columns[3][1], np.stack((predictions["Before", 1][0], predictions["Decay", 2][0])))
    exam = SimpleNamespace(kind="breakout", S=64, frames=np.zeros((1, 301, 64, 64), np.uint8),
                           state={"live": np.zeros((1, 301), bool)})
    for key, values in selected.items():
        values.append(not values[0])
    frames = M.movie(exam, "Discs", "court", [0, 0], [200, 200], ["One", "Two"], predictions, selected)
    for n, frame in enumerate(frames):
        scene, k = divmod(n, 144)
        assert frame.shape == (656, 1320, 3)
        if n == 0:
            before = frame[76:100, 794:1050].copy()
        if n == 24:
            checking = frame[76:100, 794:1050].copy()
            assert not np.array_equal(before, checking)
        if k < 32:
            assert np.array_equal(frame[76:100, 794:1050], before if k < 24 else checking)
        else:
            assert not np.array_equal(frame[76:100, 794:1050], checking)
            assert not np.array_equal(frame[76:100, 794:1050], frame[362:386, 794:1050])
        if k < 38:
            assert not frame[110, 804, 0] and not frame[396, 1066, 0]
        else:
            offset = min(k-38, 99)
            expected = [1, 52, 101, 2] if scene else [51, 2, 1, 102]
            pixels = [frame[y, x, 0] for x in (804, 1066) for y in (110, 396)]
            np.testing.assert_array_equal(pixels, np.array(expected)+offset)
    assert n == 287
