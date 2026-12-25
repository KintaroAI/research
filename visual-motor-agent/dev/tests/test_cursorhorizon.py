"""Task 00451. Exercise feedback, board readout, censoring and the two auxiliary measures."""
import numpy as np
import torch

import cursorhorizon as h
from cursorhorizon_motion import conditional_cursor, distances, route
from cursorhorizon_scores import horizon, score


def test_feedback():
    class Codec:
        def codes(self, history):
            assert history.shape[1] == 24
            return torch.arange(6)[None].float()

        def paint(self, z):
            return z/255

    class Predictor:
        def __init__(self):
            self.calls = 0

        def ahead_block(self, z):
            torch.testing.assert_close(z, (2*self.calls+torch.arange(6))[None].float())
            self.calls += 1
            return torch.tensor([[1., 2.]])

    result = h.dream(Codec(), Predictor(), torch.zeros(1, 24), 3)
    np.testing.assert_array_equal(result, [[[6, 7], [8, 9], [10, 11]]])


def test_templates():
    class Identity:
        def codes(self, x):
            return x

        def paint(self, x):
            return x.float()/255

    bank = h.reference(Identity(), "cpu")
    np.testing.assert_allclose(bank, np.broadcast_to(h.templates(), bank.shape), atol=1e-4)
    starts = np.array([[0, 35, 2], [35, 35, -1], [13, 9, -1]])
    frames = np.repeat(h.images(starts)[:, None], 4, axis=1)
    np.testing.assert_array_equal(h.decode(frames, bank), starts)
    predicted = np.stack((frames, frames), axis=1).reshape(3, 1, 8, 64, 64)
    np.testing.assert_array_equal(conditional_cursor(predicted, starts, bank), starts[:, :1])
    frames[0, :, 17:24, 17:24] = h.templates()[1]
    frames[1, :, 57:64, 49:56] = h.templates()[0]
    np.testing.assert_array_equal(h.decode(frames, bank)[:, 0], [-2, -1, 13])


def test_click_and_ambiguity():
    starts = np.array([[0, 1, 6], [0, 1, 6]], np.int16)
    actions = np.array([list("CDRCL"), list("?RRLL")], "S1")
    decoded = np.repeat(starts[:, None], 5, 1)
    decoded[0, 2:, 0] = 1
    d = h.simulate(starts, actions, decoded)
    np.testing.assert_array_equal(d["hit"], [4, 0])
    np.testing.assert_array_equal(d["valid"][0], [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(d["actual"][0, :, 0], [0, 0, 0, 1, 1, 1])
    assert not d["prefix"][1].any()
    row = score(dict(d, actions=actions), decoded, starts)
    assert row["hits_with_exact_path"] == 1
    assert row["by_step"]["stationary_exact"] == [1, 1, 0, 0, 0]


def test_horizon_stops_on_first_failure():
    valid = np.ones((30, 3), bool)
    correct = valid.copy()
    correct[:3, 0] = False
    correct[:4, 1] = False
    assert horizon(correct, valid) == 1
    assert horizon(valid[:29], valid[:29]) == 0


def test_any_shortest_route_includes_click():
    assert distances(2, 1)[0] == 4
    assert distances(2, 1)[1] == -1
    starts = np.array([[0, 2, 1]]*3, np.int16)
    actions = np.array([list(s) for s in ("DRRUCX", "DRRULC", "RDRRUC")], "S1")
    d = h.simulate(starts, actions, np.repeat(starts[:, None], 6, 1))
    eligible, good = route(d["actual"], actions)
    np.testing.assert_array_equal(eligible.sum(1), [5, 5, 5])
    np.testing.assert_array_equal(good.sum(1), [5, 4, 0])
