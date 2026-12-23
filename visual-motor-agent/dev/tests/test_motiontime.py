"""Clock, history and real-frame invariants for motion prediction."""
import numpy as np
import torch

import motiontime as M
from cliptime import collect, expand
from tencontest_inputs import overlaps


def test_clock_at_every_tick():
    count = 0
    for i in range(24001):
        assert M.updates(i) == count
        if i % 2000 >= 31:
            count += 1
    assert count == 23628
    assert M.updates(500) == 469


def test_source_excludes_every_offset():
    visit = np.arange(41, dtype=np.uint8).reshape(1, 41, 1, 1)
    h = np.concatenate([visit[:, j:j+24] for j in (0, 11, 17)])
    assert overlaps(visit, h) == [(0, 0, 0), (0, 11, 1), (0, 17, 2)]


def test_collapse_by_time_only():
    x = torch.arange(2*8*3*4).reshape(2, 8, 3, 4).float()
    for group in M.FORMATS:
        assert torch.equal(collect(expand(x, group), group), x)
    y = torch.arange(32).view(1, 32, 1, 1).float()
    assert torch.equal(collect(y, 1).flatten(), torch.arange(8)*4+1.5)
