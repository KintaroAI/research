"""Independent checks on task 00316 timing, keys and the decision rule."""
import numpy as np
import pytest
import torch

import window_check as W


def test_development_two_overlapping_cuts(monkeypatch):
    def cut(tape, offset):
        return tape[np.arange(len(offset))[:, None], offset[:, None]+np.arange(24)]

    monkeypatch.setattr(W.S, "histories", cut)
    tape = np.arange(80, dtype=np.uint8).reshape(2, 40, 1, 1)
    x = W.development(tape, np.array([0, 6], np.uint8))
    np.testing.assert_array_equal(x[0], tape[0, :32])
    np.testing.assert_array_equal(x[1], tape[1, 6:38])


def test_all_probe_inputs_and_shared_first_six_clip_key(monkeypatch):
    calls = []

    class Model:
        def __init__(self):
            self.predictor = self

        def codes(self, x):
            return x[:, ::4].float().unsqueeze(-1)/4

        def ahead_block(self, z):
            calls.append(z.flatten().tolist())
            return torch.zeros_like(z[:, :2])

        def paint(self, y):
            return y.squeeze(-1).repeat_interleave(4, dim=1)

    monkeypatch.setattr(W.S, "lag", lambda a: a.flatten())
    x = torch.arange(32, dtype=torch.uint8).reshape(1, 32, 1, 1)
    key, loss = W.probe(Model(), x)
    assert calls == [[0, 1, 2, 3], [2, 3, 4, 5], [0, 1, 2, 3, 4, 5]]
    np.testing.assert_array_equal(key, np.arange(6))
    np.testing.assert_array_equal(loss[0, :, 0], [2.5]*3)
    expected = [np.mean((np.arange(i, i+8)/255-last)**2) for i, last in ((16, 3), (24, 5), (24, 5))]
    np.testing.assert_allclose(loss[0, :, 1], expected, rtol=1.e-6)
    x[:, 24:] = 0
    other_key, changed = W.probe(Model(), x)
    np.testing.assert_array_equal(other_key, key)
    np.testing.assert_array_equal(changed[:, 0], loss[:, 0])
    assert (changed[:, 1:] != loss[:, 1:]).all()


def test_reject_changed_sample_or_probe_even_if_marks_match(monkeypatch):
    frames = np.zeros((2, 32, 1, 1), np.uint8)
    hashes = W.digests(frames)
    keys = np.ones((2, 4096))
    loss = np.ones((2, 3, 2), np.float32)
    monkeypatch.setattr(W, "probe", lambda *args: (keys, loss))
    W.verify(None, frames, keys, loss[:, 0], loss, hashes)
    with pytest.raises(AssertionError):
        W.verify(None, frames, keys, loss[:, 0]+1, loss, hashes)
    changed = loss.copy()
    changed[1, 2, 1] += 1
    with pytest.raises(AssertionError):
        W.verify(None, frames, keys, loss[:, 0], changed, hashes)
    frames[0, -1] += 1
    with pytest.raises(AssertionError):
        W.verify(None, frames, keys, loss[:, 0], loss, hashes)


def test_combined_error_strictly_above_limit():
    x = np.array([[[.0625, .0625], [.10, .09], [0, .01]]], np.float32)
    np.testing.assert_array_equal(W.flags(x, .125), [[False, True, False]])


def test_pass_all_orders_with_fresh_cap_and_improve_on_short():
    plans = [[[dict(correct=1630, passed=True) for _ in W.METHODS] for _ in range(6)] for _ in range(3)]
    assert not W.decision(plans)["advance"]
    plans[0][0][1]["passed"] = False
    plans[1][1][2]["correct"] = 1628
    assert W.decision(plans)["advance"]
    plans[2][5][2]["correct"] = 1629
    assert W.decision(plans)["passes"] == dict(Early=18, Short=17, Full=18)
    assert not W.decision(plans)["advance"]
    plans[2][5][2]["correct"] = 1630
    plans[0][3][2]["passed"] = False
    assert not W.decision(plans)["advance"]
