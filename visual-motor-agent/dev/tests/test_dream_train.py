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


@pytest.mark.parametrize("period", [3, 5, 8])
@pytest.mark.parametrize("mapping", [[2, 3, 0, 1], [0, 0, 3, 2]])
def test_learned_correspondence_and_repeated_patch_gather(period, mapping):
    # The teacher can imply a vertical flip, duplicated tiles or no movement.
    display = torch.arange(24)[:, None, None]//period
    tiles = torch.tensor([[10, 50], [120, 190]])
    cue = (tiles+display).repeat_interleave(32, 1).repeat_interleave(32, 2)[None].byte()
    prediction = torch.zeros(1, 8, 64, 64)
    final = cue[0, -1, ::32, ::32].flatten()
    layout = final[mapping].view(2, 2)
    prediction[0, period-1] = layout.repeat_interleave(32, 0).repeat_interleave(32, 1)/255.
    calls = []
    teacher = SimpleNamespace(ahead_block=lambda z: calls.append(1) or torch.zeros(1, 2))
    codec = SimpleNamespace(cfg={"tokens": 4}, codes=lambda x: torch.zeros(1, 6),
                            paint=lambda z: prediction)
    live = SimpleNamespace(codec=codec, batch=torch.empty(1, 32, 64, 64, dtype=torch.uint8))
    replay = D.Fragments(live, teacher)
    assert replay.begin(cue).tolist() == [period, *mapping]
    for offset in range(period):
        # A new visible frame supplies the actual pixels, even after calibration.
        now = cue+offset+3
        frames = replay.frames(now, offset)
        expected = now[0, -1, ::32, ::32].flatten()
        for j in range(32):
            if (24+offset+j) % period == 0:
                expected = expected[mapping]
            assert torch.equal(frames[0, j, ::32, ::32].flatten(), expected)
    assert calls == [1]
    with pytest.raises(ValueError):
        replay.frames(live.batch, 0)
    with pytest.raises(ValueError):
        replay.begin(torch.zeros_like(cue))
