"""Causal event order, costs and writer hysteresis."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

import livefive as S


def test_schedule():
    ends = S.times(48000, 16)
    assert ends[0] == 32 and len(ends) == 2999 and ends[-1] == 48000
    assert len(S.times(500, 16)) == 30
    with pytest.raises((RuntimeError, ValueError)):
        S.times(100, 7)
    assert S.times(33, 8).tolist() == [32]


def test_margin():
    greedy, quarter = (S.Router(k) for k in S.ARMS)
    x = np.ones((5, 2), np.float32)
    x[1] = .5
    for p in (greedy, quarter):
        assert p.observe(x) == 1
        assert p.write() == 1
    x[2] = .375
    assert greedy.observe(x) == 2
    assert quarter.observe(x) == 1
    x[2] -= .001
    assert quarter.observe(x) == 2
    assert quarter.write() == 2


class Codec:
    def codes(self, images):
        # Encode only the last pixel in each four-frame block.
        return images[:, 3::4, None, :1, :1].float()/255

    def paint(self, codes):
        return torch.repeat_interleave(codes[:, :, 0], 4, dim=1).expand(-1, -1, 64, 64)


def test_materialized_predictions_survive_parameter_changes():
    offsets = torch.arange(5).float()/10
    models = [SimpleNamespace(bank=SimpleNamespace(slots=[
        SimpleNamespace(ahead_block=lambda z, i=i: offsets[i].expand(1, 2, 1, 1, 1))]))
              for i in range(5)]
    x = torch.zeros((1, 32, 64, 64), dtype=torch.uint8)
    with pytest.raises((RuntimeError, ValueError)):
        S.issue(Codec(), models, x)
    pending = S.issue(Codec(), models, x[:, :24])
    original = offsets.square()
    offsets.add_(10)
    costs = S.measure(Codec(), pending, x[:, 24:])
    np.testing.assert_allclose(costs, np.repeat(original.numpy()[:, None], 2, axis=1), rtol=5e-7)
    with pytest.raises((RuntimeError, ValueError)):
        S.measure(Codec(), pending, x[:, 23:])
