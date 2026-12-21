import json

import numpy as np
import pytest
import torch

import recovery_check as K


def test_schedule_grid_and_new_followup():
    keys = list(K.keys())
    assert len(set(keys)) == 375
    assert K.label(*keys[0]) == "Quarter_01_pre"
    assert K.label(*keys[-1]) == "Slow_25_10000"
    seq = K.plan()
    assert len(seq) == 2070
    assert [i for kind, i in seq if kind == "A"] == list(range(1920, 3940))
    assert [i for i, (k, _) in enumerate(seq) if k == "Discs"] == [
        82*j-i for j in range(1, 26) for i in (2, 1)]
    assert [K.episode(25, t) for t in K.TIMES] == [2048, 2050, 2051, 2054, 2070]
    assert K.SAVES == (0, *range(40000, 779000, 41000), 779000, 789000)
    np.testing.assert_array_equal(K.indices("Main"), np.arange(492, 2070))
    np.testing.assert_array_equal(K.indices("Early"), K.indices("History")[:132])
    np.testing.assert_array_equal(K.indices("History")[-22:], np.arange(2048, 2070))


def test_which_parent_covers_each_reading(tmp_path):
    paths = small, dual, visits = [tmp_path/k for k in ("SmallReplay", "DualReplay", "Visits")]
    assert K.sources("Main", paths) == [(492, small, 246000)]
    assert K.sources("Early", paths)[-1] == (490, small, 245000)
    assert K.sources("History", paths)[5:7] == [(490, dual, 245000), (572, visits, 40000)]
    assert K.known("Slow", 6, "0", tmp_path, paths) == (dual, 246000)
    assert K.known("Split", 25, "pre", tmp_path, paths) == (visits, 778000)
    assert K.known("Quarter", 25, "10000", tmp_path, paths) == (tmp_path/"Main", 789000)
    assert K.known("Slow", 25, "10000", tmp_path, paths) is None
    assert K.known("Quarter", 6, "500", tmp_path, paths) is None


def test_source_clock_trace_and_input_order(tmp_path, monkeypatch):
    folder = tmp_path/"Early"
    folder.mkdir()
    monkeypatch.setattr(K, "source_rows", lambda job, paths: [dict(updates=938)])
    meta = dict(job="Early", seed=1, base_sha256=K.C.F.SHA256, model={}, frames_sha256=K.X.TAPE,
                device="NVIDIA GeForce RTX 4090", sources=[dict(updates=938)],
                saves=[], lr=7.5e-6, memory=None)
    seq = K.indices("Early")
    data = dict(episode=seq, sha256=np.zeros((132, 32), np.uint8),
                losses=np.zeros((132*469, 2), np.float32))

    def result(metadata=meta, **changes):
        (folder/"info.json").write_text(json.dumps(metadata))
        np.savez(folder/"training.npz", **dict(data, **changes))
        return K.trace(folder, {}, ())

    assert result()[1].shape == (132, 469, 2)
    with pytest.raises(ValueError, match="sources"):
        result(dict(meta, sources=[dict(updates=937)]))
    with pytest.raises(ValueError, match="lr"):
        result(dict(meta, lr=3.e-5))
    with pytest.raises(AssertionError):
        result(episode=seq[::-1])
    with pytest.raises(ValueError, match="loss"):
        result(losses=data["losses"][1:])


def test_overlap_includes_early_visit_six_followup():
    q = np.arange(K.STOP)[:, None]
    s = -q
    parts = dict(Early=q[K.indices("Early")], Main=q[492:], History=s[K.indices("History")])
    original = q[:492], s[:492], s[492:2050]
    joined = K.overlap(parts, *original)
    np.testing.assert_array_equal(joined["Quarter"], q)
    np.testing.assert_array_equal(joined["Split"], s)
    for key, index in (("Early", -20), ("History", -21)):
        parts[key][index] += 1
        with pytest.raises(AssertionError):
            K.overlap(parts, *original)
        parts[key][index] -= 1


def test_check_float32_snapshot_from_double_slow(tmp_path, monkeypatch):
    monkeypatch.setattr(K.C.F, "PARAMETERS", 3)
    (tmp_path/"weights").mkdir()
    target = tmp_path/"weights"/"Slow_06_pre.pt"
    original = torch.tensor([0.51, 1.6, 9.3], dtype=torch.float64)
    torch.save(original, tmp_path/"slow_245000.pt")
    args = tmp_path, ("Slow", 6, "pre"), (None, tmp_path, None)
    torch.save(original.float(), target)
    assert torch.equal(K.weights(*args), original.float())
    torch.save(original, target)
    with pytest.raises(ValueError, match="Invalid predictor"):
        K.weights(*args)
    torch.save(original.float()+1, target)
    with pytest.raises(ValueError, match="Changed predictor"):
        K.weights(*args)


def test_video_origins_are_scored_examples(tmp_path):
    path = tmp_path/"example.npz"
    data = {k: np.zeros(shape, np.uint8) for k, shape in K.SHAPES.items()}
    data["A_video"][:, 5] = 17
    data["Discs_video"][6] = 20
    np.savez_compressed(path, **data)
    K.archive(path)
    for k, index in (("A_video", (6, 6)), ("Discs_video", 7)):
        data[k][index] = 1
        np.savez_compressed(path, **data)
        with pytest.raises(AssertionError):
            K.archive(path)
        data[k][index] = 0


def test_distinguish_letters_from_last_grid_and_opposite():
    grid = np.arange(16)[None, None]
    truth = K.C.IDS[grid]
    guesses = tuple(np.roll(truth, i, axis=-1) for i in (0, -1, -2))
    scores = K.letters(K.C.pixels(grid), guesses)
    assert scores["correct"] == scores["clear_correct"] == 16
    assert scores["frame_correct"] == scores["frame_clear_correct"] == 1
    assert scores["previous"] == scores["opposite"] == 0
    scores = K.letters(K.C.pixels(np.roll(grid, -1, axis=-1)), guesses)
    assert scores["previous"] == 16 and scores["correct"] == 0


def test_detector_wrapping_thresholds_ties_and_missing():
    bg = np.zeros((6, 64, 64), np.uint8)
    shape = np.zeros_like(bg, bool)
    shape[:, 0, 0] = True
    target = K.template(dict(B=bg, paint=100, shape=shape, paintable=True,
                             ok=np.ones(6, bool), wrap=True, axis="xy"))
    x = bg.copy()
    x[0, 0, -2] = 100  # wrapped hit exactly two pixels away
    x[1, 2, 1] = 100   # located, too far
    x[2, 0, [1, 6]] = 100  # tied near and distant candidates
    x[3, 0, 9] = 100   # outside the search region
    x[4, 0, 0] = 50    # no improvement over the background
    x[5, 0, [0, 3]] = [90, 100]  # better match outside two pixels
    assert K.detect(x, target) == (2, 2)


def row(food=55., a=90.):
    return dict(pct=dict(A=a, Discs=food))


def visits():
    return {str(j): {t: row() for t in K.TIMES} for j in range(1, 26)}


def test_first_recovery_then_relapse_and_unresolved():
    data = visits()
    assert K.summarize(data)["recovery"]["means"] is None
    for j, food in enumerate(((50, 53, 54, 52), (49, 52, 55, 54),
                              (47, 52, 51, 56), (48, 52, 51, 50), (51, 51, 51, 51)), 1):
        data[str(j)].update({d: row(x, a=88) for d, x in zip(K.DELAYS, food, strict=True)})
    end = K.summarize(data)
    r = end["recovery"]
    assert r["declines"] == [1, 2, 3, 4]
    assert r["first"] == {"1": 500, "2": 2000, "3": 10000, "4": None}
    assert r["counts"] == {"500": 1, "2000": 1, "10000": 1, "none": 1}
    assert r["below_10000"] == [1, 4]
    assert r["means"]["0"] == dict(A=-2., Discs=-6.5)
    assert end["means"]["0"] == dict(A=-10/25, Discs=-30/25)


def test_protection_uses_original_times_and_competition_is_one_sided():
    arms = {arm: dict(visits=visits()) for arm in K.ARMS}
    q = arms["Quarter"]["visits"]
    q["1"]["0"] = row(10, a=0)
    q["6"]["0"] = row(20, a=85)
    q["25"]["10000"] = row(10, a=0)
    for j in range(21, 26):
        q[str(j)]["pre"] = row(50, a=86)
    state = K.decision(row(), arms)
    assert state["competitive"]
    assert state["arms"]["Quarter"] == dict(worst_food_pct=50, minimum_a_pct=85,
        mean_6_10=55, mean_21_25=50, final_food_pct=50, final_a_pct=86, protective=True, sustained=True)
    assert state["quarter_minus_split_pp"]["final_a_pct"] == -4
    assert state["absolute_pp"]["final_a_pct"] == 4
    q["25"]["0"] = row(a=84)
    q["25"]["pre"] = row(49)
    state = K.decision(row(), arms)
    assert not state["competitive"]
    assert not state["arms"]["Quarter"]["protective"]
    assert not state["arms"]["Quarter"]["sustained"]
    q["25"]["pre"] = row(65)
    assert K.decision(row(), arms)["competitive"]
