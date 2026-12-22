from types import SimpleNamespace

import pytest
import torch

from inherit_train import ARMS,Trial


@pytest.mark.parametrize("arm",ARMS)
def test_new_writer_changes_only_the_specified_arrays(arm):
    values = torch.arange(6.).reshape(3,2)
    moments = torch.arange(12.).reshape(3,2,2)
    live = SimpleNamespace(private=torch.zeros(2),moments=torch.zeros(2,2),clock=torch.zeros(()),
                           live=torch.zeros(4),ids=torch.tensor([1,3]))
    bank = SimpleNamespace(values=values.clone(),moments=moments.clone(),steps=torch.arange(3.))
    session = SimpleNamespace(bank=bank,live=live,active=3,n=3,run=0,ledger=[],pending=[])
    base = {"weights":torch.arange(4.)+10}
    s = Trial(session,arm,base)
    s.limit = 10**6
    s.recruit(1)
    s.switch(3)
    torch.testing.assert_close(bank.values[:3],values)
    torch.testing.assert_close(bank.moments[0],moments[1])
    assert bank.steps[0]==1 and s.resident==[1,3]
    expected = values[1] if arm!="Base" else base["weights"][live.ids]
    torch.testing.assert_close(live.private,expected)
    torch.testing.assert_close(live.live[live.ids],expected)
    torch.testing.assert_close(live.moments,moments[1] if arm=="Full" else torch.zeros(2,2))
    assert live.clock.item()==int(arm=="Full")
