from types import SimpleNamespace

import torch

from repack_train import IDLE,Residents,payload


def fake():
    live = SimpleNamespace(private=torch.zeros(2),moments=torch.zeros(2,2),clock=torch.zeros(()),
                           live=torch.zeros(4),ids=torch.tensor([1,3]))
    bank = SimpleNamespace(values=torch.arange(6.).reshape(3,2),
                           moments=torch.arange(12.).reshape(3,2,2),steps=torch.arange(3.))
    session = SimpleNamespace(bank=bank,live=live,active=3,n=3,run=0,ledger=[],
                              pending=[torch.zeros_like(x) for x in (live.private,live.moments,live.clock)])
    r = Residents(session)
    r.limit = 10**6  # Only for this two-coordinate test double.
    return r


def test_recruit_clones_parent_and_preserves_read_only_parameters():
    learner = fake()
    values = learner.bank.values.clone()
    moments = learner.bank.moments.clone()
    learner.recruit(1)
    b = learner.bank
    torch.testing.assert_close(b.values[:3],values)
    torch.testing.assert_close(b.values[3],values[1])
    torch.testing.assert_close(b.moments[0],moments[1])
    torch.testing.assert_close(b.moments[1],moments[1])
    assert b.steps.tolist()==[1,1]
    learner.switch(3)
    for i in range(64):
        learner.live.private.add_(1)
        learner.live.moments.add_(2)
        learner.live.clock.add_(1)
        learner.updated(i+1)
    learner.switch(IDLE)
    torch.testing.assert_close(b.values[3],values[1]+32)
    torch.testing.assert_close(b.values[:3],values)
    torch.testing.assert_close(b.moments[0],moments[1])
    torch.testing.assert_close(b.moments[1],moments[1]+64)
    assert b.steps.tolist()==[1,33]


def test_payload_allows_both_key_and_private_state():
    assert payload(torch.empty(4,15808),torch.empty(2,2,15808),5)*4==587776
    assert payload(torch.empty(3,15808),torch.empty(3,2,15808),4)*4==634624
