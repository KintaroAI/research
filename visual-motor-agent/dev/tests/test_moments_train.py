from types import SimpleNamespace

import pytest
import torch

from moments_train import Transfer,ARMS


@pytest.mark.parametrize("arm",ARMS)
def test_clock_step_and_moments(arm):
    values = torch.arange(6.).reshape(3,2)
    moments = torch.arange(12.).reshape(3,2,2)
    b = SimpleNamespace(values=values.clone(),moments=moments.clone(),steps=torch.arange(3.)+400)
    session = SimpleNamespace(bank=b,live=None,active=3,n=3,run=0,ledger=[],pending=[])
    trial = Transfer(session,arm)
    trial.limit = 10**6
    trial.recruit(1)
    assert b.steps.tolist()==[401.,401.]
    torch.testing.assert_close(b.values[3],values[1])
    torch.testing.assert_close(b.values[:3],values)
    torch.testing.assert_close(b.moments[0],moments[1])
    assert not b.moments[1,0].any()
    torch.testing.assert_close(b.moments[1,1],moments[1,1] if arm=="Scale" else torch.zeros(2))
