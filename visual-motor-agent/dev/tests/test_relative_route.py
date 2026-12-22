import numpy as np

from relative_route import isolated, proposal, read_pair, R


def test_minimum_and_rival():
    x = np.array([[.50,.25,-.10],[.499,.01,.001],[.6,.31,.2],[.55,-np.inf,-np.inf]])
    np.testing.assert_array_equal(isolated(x),[True,False,False,False])


def test_include_familiar_rival_and_preserve_class():
    n = np.full(3,100)
    h = np.array([100,0,100])
    sums = np.eye(4,dtype=np.float32)[:3]*100
    x = np.array([.60,.31,0,0])
    assert proposal(sums,n,h,x,True,R.REFUSE)[0]==R.REFUSE
    x[1] = .29
    j,sim,cut,won = proposal(sums,n,h,x,True,R.REFUSE)
    assert won and j==0 and sim<cut
    assert proposal(sums,n,h,x,False,R.REFUSE)[0]==R.REFUSE


def test_new_readout_only_when_isolated():
    n = np.full(3,100)
    h = np.array([100,0,100])
    sums = np.eye(4,dtype=np.float32)[:3]*100
    q = np.array([[.6,.29,0,0],[.6,.31,0,0],[.99,.1,0,0]])
    after,before = read_pair(sums,n,h,np.array([0,3,2],np.uint8),q)
    np.testing.assert_array_equal(after,[0,3,0])
    np.testing.assert_array_equal(before,[3,3,0])
