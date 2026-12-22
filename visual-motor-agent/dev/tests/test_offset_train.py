"""Validate staggered promotion on a changing fake parameter and optimizer clock."""
from types import SimpleNamespace

import torch

from offset_train import Offset


def test_pending_does_not_alias_visible_and_clears():
    learner = SimpleNamespace(private=torch.zeros(1),moments=torch.zeros(2,1),clock=torch.zeros(()))
    bank = SimpleNamespace(learner=learner,values=torch.zeros(3,1),
                           moments=torch.zeros(3,2,1),steps=torch.zeros(3))
    session = Offset(bank)
    session.active = 1
    for i in range(1,101):
        learner.clock.fill_(i)
        learner.private.fill_(i+10)
        learner.moments.fill_(2*i)
        session.updated(i)
        k = 32*(i//32-1)+8 if i>=32 else 0
        assert int(bank.steps[1]) == k
        assert (bank.values[1] == (k+10 if k else 0)).all()
        assert (bank.moments[1] == 2*k).all()
        if i%32 < 8:
            assert not any(p.any() for p in session.pending)
        else:
            assert session.pending[-1] == i//32*32+8
    assert [t for t,j,h in session.ledger] == [8,40,72]
    assert not bank.steps[[0,2]].any()
