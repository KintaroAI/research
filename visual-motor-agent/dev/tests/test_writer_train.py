import numpy as np

from spread_run import winner
from writer_train import assign, deploy, pick


def test_guard_only_changes_close_occupied_challenges():
    totals = np.eye(3)
    counts = np.ones(3)
    assert pick("Guard",totals,counts,np.array([.68,.70,.1]),0)==0
    assert pick("Guard",totals,counts,np.array([.62,.70,.1]),0)==1
    assert pick("Spread",totals,counts,np.array([.68,.70,.1]),0)==1
    counts[2] = 0
    totals[2] = 0
    assert pick("Guard",totals,counts,np.array([.40,.41,.95]),0)==2


def test_deploy_cannot_write():
    rng = np.random.default_rng(4)
    keys = rng.normal(size=(24,16))
    keys /= np.linalg.norm(keys,axis=1)[:,None]
    s = assign("Guard",keys,(0,500,1000,4000,12000))
    np.testing.assert_array_equal(s["counts"].sum(-1),[0,1,2,8,24])
    saved = s["sums"].copy()
    for total,count in zip(s["sums"],s["counts"],strict=True):
        predicted = deploy(total,count,keys)
        np.testing.assert_array_equal(predicted,[winner("Spread",total,count,key) for key in keys])
    np.testing.assert_array_equal(saved,s["sums"])


def test_causal():
    x = np.eye(3)[[0,1,2,0,1,2,1]]
    for method in ("Guard","Spread"):
        a = assign(method,x,(0,1000,3500))
        b = assign(method,x[:2],(0,1000))
        np.testing.assert_array_equal(a["chosen"][:2],b["chosen"])
        np.testing.assert_array_equal(a["sums"][:2],b["sums"])
