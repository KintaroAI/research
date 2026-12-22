from types import SimpleNamespace

import pytest
import torch

from resident_train import Working,IDLE


def build(replace=True):
    s = Working.__new__(Working)
    s.bank = SimpleNamespace(values=torch.arange(8.).reshape(4,2),
                             moments=torch.arange(8.).reshape(2,2,2),steps=torch.tensor([7.,11.]))
    s.live = SimpleNamespace(private=torch.zeros(2),moments=torch.zeros(2,2),clock=torch.zeros(()),
                             live=torch.zeros(4),ids=torch.tensor([1,3]))
    s.replace,s.active,s.resident,s.run = replace,IDLE,[1,3],0
    s.ledger,s.value_hashes = [],[]
    s.pending = [torch.zeros_like(x) for x in (s.live.private,s.live.moments,s.live.clock)]
    return s


def run(s,j,n):
    for i in range(n):
        s.switch(j)
        s.live.private.add_(1)
        s.live.moments.add_(2)
        s.live.clock.add_(1)
        s.updated(i+1)


def test_interruption_keeps_both_optimizer_histories():
    s = build()
    b = s.bank
    frozen = [v.clone() for v in (b.values,b.moments,b.steps)]
    s.switch(0)
    assert s.cold and not s.live.moments.any() and s.live.clock==0
    run(s,0,63)
    s.switch(IDLE)
    assert s.resident==[1,3] and not s.cold and s.evicted==IDLE
    for before,now in zip(frozen,(b.values,b.moments,b.steps)):
        torch.testing.assert_close(before,now)
    torch.testing.assert_close(s.live.private,b.values[0])


def test_cold_commit_replaces_oldest_once_and_keeps_both_values():
    s = build()
    values = s.bank.values.clone()
    run(s,0,64)
    assert s.evicted==1 and s.resident==[3,0]
    assert s.bank.steps.tolist()==[11,32]
    torch.testing.assert_close(s.bank.values[0],values[0]+32)
    torch.testing.assert_close(s.bank.values[1:],values[1:])
    run(s,0,32)
    assert s.evicted==IDLE and s.bank.steps.tolist()==[11,64]
    s.switch(1)
    assert s.cold
    torch.testing.assert_close(s.live.private,values[1])


def test_warm_commit_updates_recency_without_eviction():
    s = build(False)
    run(s,1,64)
    assert s.resident==[3,1] and s.evicted==IDLE
    assert s.bank.steps.tolist()==[11,39]
    with pytest.raises((ValueError,AssertionError,RuntimeError),match="Parked"):
        s.switch(2)
