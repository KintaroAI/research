"""Task 00407. Check time alignment, initialization, and matched scores."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cliptime as c
import cliptime_scores as s
from latent_wm import Predictor


@pytest.mark.parametrize("g", c.GROUPS)
def test_targets_do_not_change_real_time(g):
    x = torch.arange(8.).reshape(1, 8, 1, 1)
    y = c.expand(x, g)
    for i, grid in enumerate(y.reshape(-1, 4)):
        assert grid.tolist() == [i*g+j*g//4 for j in range(4)]
    assert torch.equal(c.collect(y, g), x)


def test_collapse_before_rounding():
    x = torch.tensor([1., 2., 3., 4.]).repeat(8).view(1, 32, 1, 1)
    assert (c.collect(x, 1) == 2.5).all()
    with pytest.raises(ValueError):
        c.collect(x, 2)


@pytest.mark.parametrize("g", c.GROUPS)
def test_positions(g):
    q = Predictor(4, 2, 4, 8, 12, 1, 3, block=2)
    old = q.when.detach().clone()
    c.positions(q, g)
    assert q.block == 8//g and q.window == 6+8//g
    torch.testing.assert_close(old[:6], q.when[:6], atol=0, rtol=0)
    torch.testing.assert_close(old[6:], q.when[6:].reshape(2, -1, 1, 12).mean(1))
    assert torch.unique(q.when[6:], dim=0).shape[0] == 8//g
    assert q.ahead_block(torch.zeros(1, 6, 4, 2, 2)).shape == (1, 8//g, 4, 2, 2)


def test_paired_counts():
    hit = np.ones((7, 128, 16), bool)
    hit[[0, 1, 6]] = False
    a, b = s.measures(hit), s.measures(~hit)
    assert a["steady"] == b["boundary"] == 100 and a["boards"] == 512
    d = s.compare(a, b, (hit, ~hit))
    assert d["all"]["repaired"] == 8192 and d["all"]["regressed"] == 6144
    assert d["mixed"]["repaired"] == 0
    with pytest.raises(ValueError):
        s.measures(hit[1:])


def test_gate_edges():
    a = [dict(overall=0, boundary=b, steady=-2) for b in [10, 10, 5, 5, 0, 0]]
    assert s.decision(a)["passed"]
    a[-1]["steady"] = -3
    assert not s.decision(a)["passed"]
    with pytest.raises(ValueError):
        s.decision(a[:5])
