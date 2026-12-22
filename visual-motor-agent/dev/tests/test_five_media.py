import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

import five_media as M


def test_switches_inside_and_between_visits():
    visits = (("A", 99, 3), ("D", 1, 2), ("A", 102, 2))
    plan = (("A", 99), ("A", 100), ("A", 101), ("D", 1), ("D", 2), ("A", 102), ("A", 103))
    bounds = M.timeline(plan, visits)
    np.testing.assert_array_equal(bounds, [0, 3, 5, 7])
    assert M.switches(np.array([1, 2, 2, 3, 2, 2, 0]), bounds) == (3, 1)
    with pytest.raises(ValueError):
        M.timeline(plan[::-1], visits)


def test_example_uses_this_history_even_if_another_model_wins_more_often():
    choices = [{"D":(np.full(896, 1., np.float32), i)} for i in range(5)]
    choices[4]["D"][0][384] = .5
    choices[3]["D"][0][0] = .5
    counts = [894, 0, 0, 1, 1]
    assert M.choose(choices, counts, "D") == (4, 4)
    with pytest.raises(AssertionError):
        M.choose(choices, counts[::-1], "D")


def test_test_horizon_and_example_alignment(tmp_path):
    arrays = {}
    for w in M.WORLD:
        arrays[w+"_loss"] = np.ones((M.ROWS[w], 2), np.float32)
        samples = np.zeros((len(M.SAMPLES[w]), 8, 64, 64), np.uint8)
        samples[-1, M.HORIZON[w]-1] = 20
        arrays[w+"_sample"] = samples
    path = tmp_path/"x.npz"
    np.savez(path, **arrays)
    result = M.examples(path)
    for w in M.WORLD:
        assert (result[w][0] == 2).all() and (result[w][1] == 20).all()


def test_frame_samples_match_training_and_reject_a_different_episode(tmp_path):
    tape = tmp_path/"frames.npy"
    x = np.arange(500, dtype=np.uint8)[:, None, None]*np.ones((1, 64, 64), np.uint8)
    np.save(tape, x)
    a = np.frombuffer(hashlib.sha256(x).digest(), np.uint8)
    plan = [("Discs", 0)]
    view = M.training_inputs(plan, tape, [a])
    np.testing.assert_array_equal(view[0, :, 0, 0], [23, 30, 37, 44])
    with pytest.raises(AssertionError):
        M.training_inputs(plan, tape, [a+1])


def test_movie_shows_each_decision_and_all_checks_in_order(monkeypatch):
    data = SimpleNamespace(bounds=np.array([0, 2, 4]), plan=range(4), ticks=(0, 500, 1000, 2000))
    monkeypatch.setattr(M, "training", lambda _, i: [(i, 1)])
    monkeypatch.setattr(M, "forecast", lambda _, tick: f"check{tick}")
    assert [p for p, _ in M.scenes(data, ())] == ["check0", 0, "check500", 1, "check1000", 2, 3, "check2000"]
