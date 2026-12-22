"""Task 00337. Reuse predictions across arms without conflating their readouts."""
import hashlib
import json

import numpy as np
import pytest

import synapse_eval as S


def test_own_routes_override_shared_trace_only_for_that_arm(tmp_path):
    letter = tmp_path/"letter"
    (letter/"Steady").mkdir(parents=True)
    default = {w+"_route": np.zeros((len(S.SAVES), size), np.uint8)
               for w, size in S.ROWS.items()}
    default["D_route"][S.SAVES.index(6000)] = 1
    np.savez(letter/"Steady"/"selection.npz", **default)
    ids = np.arange(S.vectors.PRIVATE, dtype=np.int64)
    values = np.zeros((3, len(ids)), np.float32)
    values[1, 7] = 0.25
    arms = ["Ranked", "Custom"]
    for arm in arms:
        (tmp_path/arm).mkdir()
        np.savez(tmp_path/arm/"6000.npz", indices=ids, values=values)

    def override(slot):
        own = {w+"_route": np.full((1, size), slot, np.uint8) for w, size in S.ROWS.items()}
        np.savez(tmp_path/"Custom"/"selection.npz", ticks=np.array([6000], np.int64), **own)

    override(2)
    got, unique, records = S.inventory(tmp_path, letter, arms, [6000])
    np.testing.assert_array_equal(got, ids)
    assert len(unique) == 2
    names, key = records["Ranked", 6000]
    assert names == records["Custom", 6000][0]
    assert names[1] == hashlib.sha256(values[1].tobytes()).hexdigest()
    assert (key["D"] == 1).all() and (key["E"] == 0).all()
    assert (records["Custom", 6000][1]["D"] == 2).all()
    with pytest.raises(ValueError, match="missing"):
        S.inventory(tmp_path, letter, ["Custom"], [500])
    override(3)
    with pytest.raises(ValueError, match="slot"):
        S.inventory(tmp_path, letter, arms, [6000])
    override(2)
    np.savez(tmp_path/"Custom"/"6000.npz", indices=ids+1, values=values)
    with pytest.raises(AssertionError):
        S.inventory(tmp_path, letter, arms, [6000])


def test_same_position_joint_and_directional_substitutions():
    a = np.zeros((896, 16), np.uint8)
    d, e = a.copy(), a+2
    d[:, 8:] = 1
    slots = []
    for i in range(4):
        loss = np.zeros(896, np.float32)
        page = d if i == 0 else e
        slots.append(dict(A=(loss, a), D=(loss, page), E=(loss+3-i, page),
                          Discs=(np.zeros(1024), np.tile([2, 1], (1024, 1)))))
    key = {w: np.zeros(size, np.uint8) for w, size in S.ROWS.items()}
    key["D"][::2] = 1
    key["E"][::4] = 3
    rows = S.table(slots, key, dict(A=a, D=d, E=e))
    assert tuple(rows) == ("Key", "Auto", "First", "Second", "Third", "Fourth")
    assert rows["Key"]["pct"] == dict(A=100., D=50., E=25., joint=50., DE=0.,
                                      Discs=100., poison=50.)
    assert rows["Key"]["replacement"] == 7168 and rows["Key"]["reverse"] == 10752
    assert rows["Auto"]["both"] == 14336 and rows["Auto"]["pct"]["DE"] == 100.
    assert rows["Auto"]["choice"]["D"] == [896, 0, 0, 0]
    assert rows["Auto"]["choice"]["E"] == [0, 0, 0, 896]
    assert rows["First"]["reverse"] == rows["Second"]["replacement"] == 14336
    assert rows["First"]["replacement"] == rows["Second"]["reverse"] == 0


def test_rendered_answers_cached_across_arms_and_ticks(tmp_path, monkeypatch):
    folder = tmp_path/"forecasts"
    folder.mkdir()
    key = {w: np.zeros(size, np.uint8) for w, size in S.ROWS.items()}
    arrays = {}
    for w, size in S.ROWS.items():
        if w == "Discs":
            pixels = np.zeros((size, 64, 64), np.uint8)
            sample = np.zeros((1, 8, 64, 64), np.uint8)
        else:
            case = S.exam() if w == "E" else S.cross_data.exam(w)
            pixels = S.cross_data.render(case["future"][:, :, 6].reshape(896, 16))
            sample = np.zeros((2, 8, 64, 64), np.uint8)
            sample[:, 6] = pixels[[0, 384]]
        arrays[w+"_loss"] = np.ones((size, 2), np.float32)
        arrays[w+"_pixels"], arrays[w+"_sample"] = pixels, sample
    np.savez(folder/"shared.npz", **arrays)
    calls = []

    def motion(ids, pixels):
        calls.append(len(ids))
        return {name: {"hits": np.ones(len(ids), int)} for name in ("food", "poison")}

    monkeypatch.setattr(S.cross_discs, "cases", lambda: None)
    monkeypatch.setattr(S.cross_discs, "read", motion)
    records = {}
    for arm in ("Ranked", "Shuffled"):
        (tmp_path/arm).mkdir()
        for t in (0, 6000):
            records[arm, t] = ("shared",)*3, key
    S.forecasts(tmp_path, None, None, None, {"shared": None})
    S.score(tmp_path, ["shared"], records, 2)
    assert calls == [1024]
    for arm, t in records:
        row = json.loads((tmp_path/arm/f"score_{t}.json").read_text())["Key"]
        assert row["D"] == row["E"] == row["both"] == 14336
        assert row["pct"]["joint"] == 100. and row["pct"]["Discs"] == 50.
    arrays["E_sample"][1, 6] = 0
    with pytest.raises(AssertionError):
        S.unpack(arrays)
