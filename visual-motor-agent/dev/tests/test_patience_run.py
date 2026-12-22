import numpy as np

from patience_run import route,result
from window_run import assign


def test_require_unbroken_streak():
    ix = [0]*10+[1,1,0,1,1,1,1]
    chosen,request,held,_,counts,_ = route(np.eye(2)[ix],np.zeros(len(ix),bool),3)
    assert chosen.tolist()==[0]*15+[1,1]
    assert np.flatnonzero(request).tolist()==[0,10,11,13,14,15]
    assert held[9:].tolist()==[False,True,True,False,True,True,False,False]
    assert counts.tolist()==[15,2,0]


def test_mark_change_preserves_request_but_only_current_mark_is_stored():
    keys = np.eye(2)[[0]*10+[1]*3]
    flags = np.array([False]*10+[True,True,False])
    chosen,request,held,sums,counts,high = route(keys,flags,3)
    assert chosen[-3:].tolist()==[0,0,1] and held.sum()==2
    assert high.tolist()==[2,0,0] and counts.tolist()==[12,1,0]
    assert sums[1].tolist()==[0.,1.]


def test_one_is_exactly_old_rule():
    rng = np.random.default_rng(3)
    keys = rng.normal(size=(150,14))
    keys /= np.linalg.norm(keys,axis=1,keepdims=True)
    flags = rng.random(len(keys))>.5
    chosen,_,held,sums,_,_ = route(keys,flags,1)
    ref,snap = assign(keys,flags,{len(keys)})
    assert not held.any()
    np.testing.assert_array_equal(ref,chosen,strict=True)
    np.testing.assert_array_equal(sums,snap[0],strict=True)


def test_both_orders_required():
    a = dict(One=dict(passed=False),Sixteen=dict(passed=True))
    b = dict(One=dict(passed=True),Sixteen=dict(passed=False))
    assert result([a,a])["advance"]
    assert not result([a,b])["advance"]
