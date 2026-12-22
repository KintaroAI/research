import numpy as np
import pytest

import temper_media as M


def test_quarter_rate_persists_through_promotion_until_idle_or_change():
    writes = np.r_[np.full(5,3),4,np.full(137,0),4,np.full(46,0),np.full(60,1),4]
    cold = np.zeros(len(writes),bool)
    cold[6] = True
    cold[190] = True
    slow = M.slow_runs(writes,cold)
    assert not slow[:6].any()
    assert slow[6:143].all()
    assert not slow[143:190].any()
    assert slow[190:-1].all() and not slow[-1]


@pytest.mark.parametrize("i",[1,2])
def test_reject_in_run_or_idle_cold_start(i):
    cold = np.arange(4)==i
    with pytest.raises(ValueError):
        M.slow_runs(np.array([1,1,4,2]),cold)


def test_average_and_worst_are_not_interchangeable():
    rows = [dict(pct=dict(DF=60,joint=60,D=80,E=80,Discs=45),paddle=dict(n=100,hits=n),
                 ball=dict(hits=1)) for n in (69,71,85)]
    assert M.metrics(rows)==(69,75,2,3)
