import numpy as np
import pytest
import torch

import duration_train as D


def test_draws_follow_original_and_avoid_episode_cuts():
    starts = D.draws()
    assert starts.shape == (80000, 3, 16)
    np.testing.assert_array_equal(starts[:40000], D.P.draws(), strict=True)
    assert not np.array_equal(starts[:40000], starts[40000:])
    assert 0 <= starts.min() and starts.max() < 32000
    assert (starts % 500 <= 496).all()


def test_match_rejects_drift_and_loads_frozen(tmp_path):
    model = D.P.vision("cpu")
    tick = D.SAVES[0]
    costs = torch.zeros(tick, 3)
    prior = costs.numpy().copy()
    torch.save(dict(**D.metadata(model), tick=tick, state=model.state_dict()), tmp_path / "vision_40000.pt")
    D.match(model, tmp_path, tick, costs, prior)
    restored = D.load(tmp_path, tick)
    assert not restored.training and not any(p.requires_grad for p in restored.parameters())
    prior[-1, 2] = 1
    with pytest.raises(AssertionError):
        D.match(model, tmp_path, tick, costs, prior)
    with torch.no_grad():
        next(model.parameters()).fill_(3)
    with pytest.raises(AssertionError):
        D.match(model, tmp_path, tick, costs, costs.numpy())
    with pytest.raises(ValueError):
        D.load(tmp_path, 10000)
