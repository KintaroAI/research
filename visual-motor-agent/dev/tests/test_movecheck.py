"""Regression checks on the fitting side of the direction diagnostic."""
import json

import numpy as np
import pytest

from movecheck import TEST, layouts
import movecheck_fit as probe


def test_equal_weight_per_direction_and_no_action():
    pairs, truth = layouts()
    assert np.bincount(truth[TEST:]).tolist() == [57]*4
    assert not set(map(tuple, pairs[:TEST])).intersection(map(tuple, pairs[TEST:]))
    held, y = pairs[:TEST], truth[:TEST]
    left = probe.metric(held, y, np.full_like(y, 2))
    assert left["correct"] == 75 and left["balanced"] == 25
    for index in (4, 5):
        missed = probe.metric(held, y, np.full_like(y, index))
        assert missed["correct"] == missed["closer"] == missed["balanced"] == 0
    other = probe.metric(np.array([[6, 0], [0, 6], [7, 0], [1, 2]]),
                         np.arange(4), np.array([0, 1, 0, 3]))
    assert other["correct"] == 3 and other["closer"] == 4


def test_ridge_intercept_and_shared_permutations():
    y = probe.targets(np.tile(np.arange(4), 8))
    x = y[:, :4] + np.array([0, 5, -8, 32])
    w = probe.fit(x, y)
    assert w.shape == (5, 132)
    np.testing.assert_array_equal(probe.targets(np.tile(np.arange(4), 8)), y)
    np.testing.assert_allclose(y.sum(0), 8)
    np.testing.assert_allclose(x.mean(0) @ w[:-1] + w[-1], .25)
    np.testing.assert_array_equal(probe.predict(x, w)[0], np.tile(np.arange(4), 8))
    flat = np.ones_like(x)
    np.testing.assert_array_equal(probe.predict(flat, probe.fit(flat, y)),
                                  np.zeros((33, len(x))))


def test_run_never_recenters_locked_reader_or_fits_to_test_rows(tmp_path, monkeypatch):
    pairs, y = layouts()
    parent = tmp_path/"source.json"
    scores = {str(t): dict(held=dict(teacher=180, closer=180, hit=1)) for t in (100000, 100008)}
    parent.write_text(json.dumps(dict(arms=dict(Fresh=dict(scores=scores)))))
    monkeypatch.setattr(probe, "manifest", lambda *_: {})
    monkeypatch.setattr(probe, "checked", lambda *_: parent)
    monkeypatch.setattr(probe, "SCHEDULE", {"Fresh": (100000, 100008)})
    monkeypatch.setattr(probe, "STAGES", ("L6",))
    x = np.eye(4)[y]
    for variant in range(2):
        out = tmp_path/str(variant)
        (out/"features").mkdir(parents=True)
        np.savez(out/"boards.npz", pairs=pairs, labels=y)
        for t in (100000, 100008):
            z = x.copy()
            if t == 100008:
                z[:, 0] += 10
            if variant:
                z[:TEST, 2] += 50
            np.savez(out/"features"/f"Fresh_{t}.npz", native=y, L6=z)
        probe.run(out, tmp_path)
    for t in (100000, 100008):
        files = [tmp_path/str(v)/"probes"/f"Fresh_{t}.npz" for v in range(2)]
        with np.load(files[0]) as base, np.load(files[1]) as changed:
            np.testing.assert_array_equal(base["weights_L6"], changed["weights_L6"])
            refit, locked = base["pred_L6"]
            np.testing.assert_array_equal(refit, y[:TEST])
            np.testing.assert_array_equal(locked, refit if t == 100000 else np.zeros(TEST))
            assert np.all(changed["pred_L6"] == 2)


@pytest.mark.parametrize("held,new,null,keep,advantage", [
    (80, 52, 51, True, True), (79, 52, 52, False, False), (90, 51, 20, True, False)])
def test_decision_boundaries(held, new, null, keep, advantage):
    def row(a, b):
        return dict(features=dict(L6=dict(locked=dict(balanced=a), refit=dict(balanced=b),
                                          null_max=null), vision=dict(refit=dict(balanced=42))))
    results = {"0": row(70, 38), "100000": row(90, 90), "300000": row(held, new)}
    assert probe.gates(results) == dict(locked_useful=keep, refit_advantage=advantage)
