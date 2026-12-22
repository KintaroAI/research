from types import SimpleNamespace

import numpy as np
import pytest
import torch

import dream_train as D


def test_rehearsal_budget():
    assert D.steps(0, 4) == 0
    assert D.steps(500, 4) == 469+118
    assert D.steps(24000, 4) == 22512+5628
    assert D.steps(48000, 4) == 45024+11256
    with pytest.raises(ValueError):
        D.steps(1, 4)


def test_incoming_is_the_only_source(monkeypatch):
    calls = []

    def frames(rule, ep, tape):
        calls.append((rule, ep, tape))
        return np.zeros((500, 64, 64), np.uint8)

    monkeypatch.setattr(D.data, "frames", frames)
    assert D.current(0).shape == (500,64,64)
    D.current(95)
    assert calls == [("D", 0, None), ("D", 95, None)]
    with pytest.raises(ValueError):
        D.current(96)


def test_four_generated_blocks_and_no_cue_or_future_in_the_student_example():
    history = torch.ones((1,6,2), requires_grad=True)
    teacher_inputs = []

    def predict(h):
        assert h.shape == history.shape
        teacher_inputs.append(h.clone())
        return torch.ones(1,2,2)

    teacher = SimpleNamespace(ahead_block=predict)
    codec = SimpleNamespace(codes=lambda x:history)
    cue = torch.zeros(1,24,64,64)
    z = D.imagine(codec, teacher, cue, "latent")
    assert not z.requires_grad
    assert z.shape == (1,8,2)
    assert z[0,:,0].tolist() == [2,2,3,3,4,4,5,5]
    assert teacher_inputs[-1][0,:,0].tolist() == [2,2,3,3,4,4]
    with pytest.raises(ValueError):
        D.imagine(codec, teacher, torch.zeros(1,32,64,64), "latent")
