import json

import numpy as np
import pytest

import five_eval as E


def test_minimum_observed_error_with_ordered_ties():
    cost = np.full((5, 6, 2), 2., np.float32)
    for i in range(5):
        cost[i, i] = [1., 0.]
        cost[(i+1) % 5, i] = [0., 1.1]
    np.testing.assert_array_equal(E.choose(cost), [0, 1, 2, 3, 4, 0])
    for invalid in (cost[:4], cost[:, :, :1], cost.astype(float)):
        with pytest.raises(ValueError):
            E.choose(invalid)
    for value in (-1., np.inf, np.nan):
        cost[4, 0, 0] = value
        with pytest.raises(ValueError):
            E.choose(cost)


def test_auto_forced_and_informed_use_different_information():
    targets = E.cross_scores.targets()
    candidates = []
    for j in range(5):
        cost = {}
        answers = {}
        for world, n in E.base.ROWS.items():
            cost[world] = np.full((n, 2), 2., np.float32)
            cost[world][np.arange(n) % 2 == j] = 0
            if world != "Discs":
                right = targets[world][1]["correct"].reshape(n, 16)
                hit = j == (3 if world == "A" else 4)
                answers[world] = right if hit else right+1, np.ones_like(right, bool)
        answers["Discs"] = {
            kind:dict(n=np.full(n, 2), hits=np.full(n, 2*int(j == best)), misses=np.zeros(n, int))
            for kind, best in (("food", 1), ("poison", 0))
        }
        candidates.append((cost, answers))
    rows = E.scores(candidates, targets)
    assert rows["Auto"]["pct"] == dict(A=0, D=0, joint=0, Discs=50, poison=50)
    assert rows["Auto"]["choice"]["A"] == [448, 448, 0, 0, 0]
    assert rows["Fourth"]["pct"]["A"] == rows["Fifth"]["pct"]["D"] == 100
    assert rows["Informed"]["pct"] == dict(A=100, D=100, joint=100, Discs=100, poison=0)
    assert rows["Informed"]["choice"]["Discs"] == [0, 1024, 0, 0, 0]
    assert rows["First"]["pct"]["joint"] == rows["Fifth"]["pct"]["joint"] == 0


def test_sample_must_reproduce_the_scored_image():
    arrays = dict(A_loss=np.zeros((896, 2), np.float32),
                  A_pixels=np.zeros((896, 64, 64), np.uint8),
                  A_sample=np.zeros((2, 8, 64, 64), np.uint8))
    arrays["A_sample"][1, 6, 0, 0] = 255
    with pytest.raises(AssertionError):
        E.decode_once(arrays)


def test_cache_reuses_identical_models_and_detects_last_weight_change(tmp_path, monkeypatch):
    weights = np.zeros((5, 2699200), np.float32)
    calls = []

    def restore(folder, tick):
        weights[4, -1] = int(tick == 1)
        return weights

    def predict(vector):
        calls.append(int(vector[-1]))
        return dict(output=np.array(calls[-1]))

    monkeypatch.setattr(E, "decode_once", lambda arrays: int(arrays["output"]))
    monkeypatch.setattr(E, "scores", lambda candidates, _: dict(Auto=dict(pct=candidates)))
    E.run(tmp_path, (0, 1, 2), restore, predict, None, 1)
    assert calls == [0, 1]
    assert len(list((tmp_path/"forecasts").glob("*.npz"))) == 2
    for tick in range(3):
        auto = json.loads((tmp_path/f"test_{tick}.json").read_text())["Auto"]
        assert auto["pct"] == [0, 0, 0, 0, int(tick == 1)]
