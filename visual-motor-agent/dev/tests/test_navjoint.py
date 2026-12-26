import numpy as np
import torch
from torch import nn

from navjoint import learn, spread
from navlatent import Dynamics


def test_target_tracks_new_projection_and_no_gradient():
    torch.manual_seed(2)
    online = nn.Conv2d(4, 64, 1)
    x = torch.randn(5, 4, 4, 4)
    table = torch.randint(5, size=(5, 4))
    logs, target = learn(Dynamics(4), online, table, x, 1., steps=2, record=True)
    np.testing.assert_array_equal(logs['online'][0], logs['ema'][0])
    np.testing.assert_allclose(logs['ema'][1], .995*logs['online'][0]+.005*logs['online'][1],
                               atol=1.e-7, rtol=0)
    assert not np.array_equal(logs['online'][1], logs['online'][0])
    assert all(p.grad is None and not p.requires_grad for p in target.parameters())


def test_spread_removes_fixed_offsets():
    z = np.array([[10, 20], [8, 18]])
    assert spread(z) == 1 and spread(z+99) == 1
