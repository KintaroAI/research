"""Task 00234. Verify the common four-frame visual interface and clip draws."""
from pathlib import Path

import numpy as np
import pytest
import torch

import printed_train as P


def test_world_weight_and_motion():
    target = torch.zeros(48, 4, 1, 2)
    target[32:, -1, 0, 1] = 1
    prediction = torch.zeros_like(target, requires_grad=True)
    prediction.data[:16].fill_(.5)
    costs = P.objective(prediction, target)
    torch.testing.assert_close(costs, torch.tensor([.25, 0, 9/40]))
    costs.mean().backward()
    torch.testing.assert_close(prediction.grad[:16].sum(), torch.tensor(1/3))
    assert not prediction.grad[16:32].count_nonzero()


def test_draws_are_balanced_and_valid():
    starts = P.draws()
    assert starts.shape == (40000, 3, 16)
    assert np.array_equal(starts, P.draws())
    for stream in starts.transpose(1, 0, 2):
        assert stream.min() >= 0 and stream.max()+4 <= 32000
        assert (stream % 500 <= 496).all()
        assert len(np.unique(stream)) == 64*497


def test_checkpoint_frozen_and_predictor_free(tmp_path: Path):
    model = P.vision("cpu")
    assert not hasattr(model, "predictor")
    assert P.L.n_params(model) == 1414148
    sample = torch.arange(4096, dtype=torch.uint8).view(1, 1, 64, 64).expand(2, 4, 64, 64)
    state = model.state_dict()
    meta = dict(tick=40000, seed=1, model=model.cfg, cell=16, domains=("court", "discs", "text"))
    path = tmp_path / "vision_40000.pt"
    torch.save(dict(state=state, **meta), path)
    frozen = P.load(tmp_path, 40000, "cpu")
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    assert frozen.codes(sample).shape == (2, 1, 64, 4, 4)
    assert torch.equal(frozen.paint(frozen.codes(sample)), model.paint(model.codes(sample)))
    torch.save(dict(state=state, **meta, unknown=1), path)
    with pytest.raises(ValueError):
        P.load(tmp_path, 40000, "cpu")
