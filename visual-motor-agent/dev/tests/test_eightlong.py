"""Unit checks for the continuous handoff, delayed targets and learning-off play."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import eight
from eightlong_control import different
import eightlong_play as live
from eightlong_replay import chunk
import eightlong_train as teacher


def test_pending_examples_across_cut():
    data, video = eight.demonstrations(100)
    # The first 70 observations were made by the earlier learner.
    x = chunk(data, 70, 100)
    for j in range(30):
        np.testing.assert_array_equal(x[j:j+32], eight.complete(video, 71+j))
        np.testing.assert_array_equal(x[j+24:j+32], video[24+63+j:24+71+j])
    with pytest.raises(ValueError):
        chunk(data, 5, 8)


def test_verify_complete_prefix_including_lights():
    old, _ = eight.demonstrations(17)
    new, _ = eight.demonstrations(18)
    teacher.prefix(new, old, 17)
    new["lights"][16, 2, 1] ^= 1
    with pytest.raises(AssertionError):
        teacher.prefix(new, old, 17)
    with pytest.raises(ValueError):
        teacher.prefix(new, {"lights": old["lights"]}, 17)


def test_checkpoints_include_pending_and_final_windows():
    assert teacher.START == eight.SAVES["demo"][-1]
    assert teacher.STOP == 500000
    assert teacher.AUDIT[:8] == list(range(100001, 100009))
    assert teacher.AUDIT[-1] == teacher.STOP
    assert teacher.CHECKS == tuple(range(100000, 500001, 50000))
    assert not set(teacher.SAVES).intersection(eight.SAVES["demo"])


def test_mismatched_age_refused_before_any_update():
    with pytest.raises(ValueError, match="number of completed updates"):
        teacher.restore(None, {"steps": 100000}, 100000, "cpu")


def test_different_handles_non_frame_data_and_batch_edges():
    x = np.zeros((270, 8, 3), np.uint8)
    y = x.copy()
    assert different(x, y) is None
    y[256, 3, 1] = 20
    assert different(x, y) == 257
    y[0, 0, 1] = 2
    assert different(x, y) == 1
    assert different(x[:, 0, 1], y[:, 0, 1]) == 1
    with pytest.raises(ValueError):
        different(x, y[:-1])


def test_frozen_rejects_weights_or_gradients():
    def frozen():
        return torch.nn.Linear(3, 2).eval().requires_grad_(False)
    a = SimpleNamespace(codec=frozen(), net=frozen())
    vision = {k: w.clone() for k, w in a.codec.state_dict().items()}
    w = torch.nn.utils.parameters_to_vector(a.net.parameters()).numpy().copy()
    known = live.unchanged(a, vision, w)
    assert len(known) == 64
    a.net.train()
    with pytest.raises(ValueError):
        live.unchanged(a, vision, w)
    a.net.eval().requires_grad_(True)
    with pytest.raises(ValueError):
        live.unchanged(a, vision, w)
    a.net.requires_grad_(False)
    a.net.bias.add_(1)
    with pytest.raises(AssertionError):
        live.unchanged(a, vision, w)


def test_matched_parameter_flag_never_enables_gradients():
    def frozen():
        return torch.nn.Linear(2, 3).eval().requires_grad_(False)
    m = SimpleNamespace(codec=frozen(), net=frozen())
    w = torch.nn.utils.parameters_to_vector(m.net.parameters()).numpy().copy()
    ref = m.codec.state_dict()
    h = live.unchanged(m, ref, w)
    m.net.requires_grad_(True)
    with pytest.raises(ValueError):
        live.unchanged(m, ref, w, match_vm445=True)
    with torch.no_grad():
        assert live.unchanged(m, ref, w, match_vm445=True) == h
        m.net.bias.grad = torch.ones_like(m.net.bias)
        with pytest.raises(ValueError):
            live.unchanged(m, ref, w, match_vm445=True)
