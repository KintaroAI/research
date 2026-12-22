from types import SimpleNamespace

import numpy as np
import torch

from buffer_train import BLOCK,Buffer,signature
from packed_train import Contexts


def learner():
    return SimpleNamespace(private=torch.nn.Parameter(torch.tensor([1.])),
                           ids=torch.tensor([0]),live=torch.tensor([1.,0.]),
                           moments=torch.zeros(2,1),clock=torch.tensor(100.))


@torch.no_grad()
def tick(s,t,j):
    s.switch(j)
    if j<s.n:
        x = s.live
        x.private.add_(1)
        x.live[0] = x.private[0]
        x.clock.add_(1)
        x.moments.add_(2)
        s.updated(t)


def test_rolls_back_exact_pending_on_every_short_break():
    for steps in (1,31,32,33,63,64,70,95,96,101):
        session = Buffer(Contexts(learner()))
        for t in range(steps):
            tick(session,t+1,2)
        assert session.live.private.item()==steps+1
        tick(session,steps+1,3)
        kept = max(0,steps//BLOCK-1)*BLOCK
        assert session.bank.steps[2].item()==100+kept
        assert session.live.private.item()==kept+1
        assert session.live.moments.tolist()==[[2*kept],[2*kept]]
        assert session.active==3 and session.run==0
        assert all(torch.count_nonzero(v)==0 for v in session.pending)


def test_switch_directly(tmp_path):
    s = Buffer(Contexts(learner()))
    for t in range(97):
        tick(s,t+1,0 if t<96 else 1)
    assert s.live.private.item()==2
    assert s.bank.values[:,0].tolist()==[65.,1.,1.]
    assert [k for k,_,_ in s.ledger]==[32,64,96]
    s.snapshot(tmp_path,97,dict(weights=torch.tensor([0.,0.])))
    with np.load(tmp_path/"97.npz") as f:
        assert f["values"][:,0].tolist()==[65.,2.,1.]
        np.testing.assert_array_equal(signature(f["values"][0],f["moments"][0],f["steps"][0]),
                                      s.ledger[1][-1])
