import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import absence_inputs as I
import absence_route as R
import absence_train as T
from packed_train import Contexts


def test_shifts_without_substitution_or_reset():
    board = I.boards(I.SEED,1)[0]
    for phase in (0,6):
        frames = I.shift(board,phase)
        for i in (0,1,7,112,2499):
            page = np.roll(board, (i+phase)//7)
            np.testing.assert_array_equal(frames[i],I.cross_data.render(page[None])[0])


def test_continuing_writer_can_update_immediately():
    prefix = np.full(31,2,np.uint8)
    now = np.repeat([2,1,0,2],[1,32,2,34]).astype(np.uint8)
    keep = T.mask("Steady",now,prefix)
    np.testing.assert_array_equal(np.flatnonzero(keep),[0,32,66,67,68])
    assert T.mask("All",now,prefix).all()
    # If the old history were reset, the first proposal would incorrectly train.
    prefix[-2] = 1
    assert not T.mask("Steady",now,prefix)[0]


def test_a_new_writer_needs_32_and_counts_restart_at_each_change():
    prefix = np.zeros(45,np.uint8)
    raw = np.repeat([1,0,1],[31,1,33]).astype(np.uint8)
    np.testing.assert_array_equal(np.flatnonzero(T.mask("Steady",raw,prefix)),[63,64])
    for arm in T.ARMS:
        with pytest.raises(ValueError):
            T.mask(arm,raw,prefix[:30])
        with pytest.raises(ValueError):
            T.mask(arm,np.array([3],np.uint8),prefix)


def test_routing_observes_only_a_completed_window_and_does_not_reset():
    rng = np.random.default_rng(332)
    clips = rng.normal(size=(99,64,4,4)).astype(np.float32)
    x = R.feature(clips[None,4*np.arange(6)])[0]
    states = np.stack([x,x,x])
    flags = np.arange(71)%4==2
    def run(n, commits=(10,10,10)):
        return R.advance(clips[:n+28],flags[:n],states.copy(),np.array(commits),
                         np.array([0,10,0]),2,(0,1,n))
    full,part = run(71),run(43)
    assert full["chosen"][0]==2
    np.testing.assert_array_equal(full["chosen"]==1,flags)
    np.testing.assert_array_equal(full["counts"][-1],10+np.bincount(full["chosen"],minlength=3))
    np.testing.assert_array_equal(full["chosen"][:43],part["chosen"])
    np.testing.assert_array_equal(full["sums"][1],part["sums"][1])
    np.testing.assert_allclose(full["sums"][1,2],2*x)
    np.testing.assert_array_equal(full["sums"][0],states)
    with pytest.raises(ValueError):
        run(43,(10,10,0))


def test_resume_values_moments_clocks_and_shared_weights(tmp_path,monkeypatch):
    learner = SimpleNamespace(ids=torch.tensor([1,3]),private=torch.zeros(2),
        moments=torch.zeros(2,2),clock=torch.tensor(0.),live=torch.tensor([-1.,0.,-1.,0.]))
    bank = Contexts(learner)
    path = tmp_path/"model.npz"
    fields = dict(indices=np.array([1,3]),values=np.arange(6,dtype=np.float32).reshape(3,2),
                  moments=np.arange(12,dtype=np.float32).reshape(3,2,2),
                  steps=np.array([917686,918459,907463]))
    np.savez(path,**fields)
    with pytest.raises(ValueError):
        T.restore(bank,path,2)
    monkeypatch.setattr(T,"CHECKPOINT",hashlib.sha256(path.read_bytes()).hexdigest())
    clock = T.restore(bank,path,2)
    np.testing.assert_array_equal(clock,fields["steps"])
    snapshot = bank.snapshot(torch.full((4,),-1.),2)
    for name,value in fields.items():
        np.testing.assert_array_equal(snapshot[name],value,strict=True)
    np.testing.assert_array_equal(learner.live.numpy(),[-1,4,-1,5])
