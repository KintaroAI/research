import numpy as np
import pytest

import handoff_run as H


@pytest.mark.parametrize("pace",H.PACES)
def test_display(pace):
    record = H.world(3,pace)
    assert record["actions"][0]==1 and record["labels"][0]==H.D
    assert len(record["labels"])==513*7-record["phase"]
    assert not np.any(np.all(record["pages"][1:]==record["pages"][:-1],axis=1))
    for j,r in enumerate(record["actions"]):
        x = record["pages"][j]
        np.testing.assert_array_equal(record["pages"][j+1],H.cross_check.NEXT[x] if r else np.roll(x,1))
    ends = np.r_[0,np.flatnonzero(np.diff(record["actions"]))+1,512]
    if pace=="Constant":
        assert len(ends)==2
    else:
        a,b = (8,16) if pace=="Rapid" else (48,80)
        assert all(a<=v<=b for v in np.diff(ends)[:-1])


def test_inertia_and_no_future():
    scores = np.array([[.44,.12,.43],[.44,.1,.48],[.44,.1,.52],[.46,.3,.45]])
    picks = H.blind(scores)
    assert picks.tolist()==[[0,2,2,0],[0,0,2,2],[0,0,0,0]]
    np.testing.assert_array_equal(picks[:,:2],H.blind(scores[:2]))


def test_signalled_discards_exact_31():
    x = np.repeat([0,2],[32,32])
    scores = np.tile([.46,.1,.47],(33,1))
    scores[0,0] = .5
    assert H.signalled(scores,x).tolist()==[0]+[3]*31+[2]
    assert not H.blind(scores)[1].any()
