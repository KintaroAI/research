"""CPU checks of step isolation, branch activity and paired controls."""
import copy

import numpy as np
import pytest
import torch

import loop_audit as A
from shift_data import render


def test_batch_union_and_top_fractions():
    trace = torch.tensor([[.1,.2,.5,.3,.2,0.,1.,1.,1.,0.,.75,.25,0.,0.]])
    masks = A.trace_check(trace, "Budget", 1, 4)
    assert masks.tolist() == [[1.,1.,1.,0.]]
    with pytest.raises(ValueError, match="active branches"):
        A.trace_check(trace, "Memory", 1, 4)
    trace[:, 10:] = torch.tensor([.6,.4,0.,0.])
    with pytest.raises(ValueError, match="top choices"):
        A.trace_check(trace, "Fatigue", 1, 4)
    trace[0, 9] = 1.
    with pytest.raises(ValueError, match="support"):
        A.trace_check(trace, "Budget", 1, 4)


def test_real_adam_fork_and_idle_invariants():
    model = A.Loop("Budget", "cpu")
    opt = A.Adam(model)
    weights = torch.tensor([.4, .6, 0., 0.]).expand(4, 16, 4)
    views = dict(model=model.state_dict(), adam=opt.state)
    old = copy.deepcopy(views)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step(weights, adapting=False)
    mask = torch.tensor([[1.,1.,0.,0.]])
    A.compare(old, views, mask, False)
    fork = copy.deepcopy(views)
    A.compare(fork, views, mask[:0], True)
    opt.step(weights.flip(2), adapting=True)
    A.compare(fork, views, mask.flip(1), True)
    with pytest.raises(ValueError, match="clock"):
        A.compare(fork, views, mask, True)
    opt.state["down"][0][1].zero_()
    with pytest.raises(ValueError, match="down idle"):
        A.compare(fork, views, mask.flip(1), True)


def test_pair_credit_requires_same_cell_both_orders_both_markers():
    indices = np.broadcast_to((12+np.arange(1536)%2)[:, None], (1536, 16))
    r, n = render(indices), render(25-indices)
    truth = dict(R=A.read(r), N=A.read(n))
    r[1, :16, :16] = r[0, :16, :16]
    n[0, -16:, -16:] = n[1, -16:, -16:]
    totals, gaps = A.paired(r, n, truth)
    assert gaps["3"]["both"] == 100*2046/2048 and gaps["4"]["both"] == 100.
    assert totals["counts"]["R"] == totals["counts"]["N"] == dict(hits=12287, n=12288)
    assert totals["counts"]["both"] == dict(hits=12286, n=12288)


def test_controls_and_fork_identity(tmp_path):
    pages = {key: np.zeros(1536, np.uint8) for key in A.VIEWS}
    np.savez(tmp_path/"Memory.npz", **pages)
    A.identities("Memory_short", pages, tmp_path)
    A.identities("Memory_0_restored", pages, tmp_path)
    pages["N"][512] = 1
    with pytest.raises(ValueError, match="hidden cues"):
        A.identities("Original", pages, tmp_path)
    pages["N"][513] = 1
    with pytest.raises(ValueError, match="hidden marker"):
        A.identities("Delay", pages, tmp_path)
    with pytest.raises(ValueError, match="differs from Memory"):
        A.identities("Memory_0", pages, tmp_path)
