import numpy as np
import pytest

from keys_model import accumulate, keys, select
from keys_scores import decisions


def test_temporal_direction():
    z = np.random.default_rng(8).normal(size=(2,6,64,4,4))
    x = keys(z,np.random.default_rng(0))
    y = keys(z[:,::-1],np.random.default_rng(0))
    np.testing.assert_allclose(x[1],y[1],atol=1.e-13)
    np.testing.assert_allclose(x[0].reshape(2,64,64),y[0].reshape(2,64,64).transpose(0,2,1),atol=1.e-13)
    assert not np.allclose(x[0],y[0])
    assert not np.allclose(x[0],x[2])
    np.testing.assert_allclose(np.linalg.norm(x,axis=-1),1)


def test_offset_and_scale():
    z = np.random.default_rng(30).normal(size=(5,6,64,4,4))
    a = keys(z,np.random.default_rng(1))
    b = keys(z*2+np.arange(64)[None,None,:,None,None],np.random.default_rng(1))
    np.testing.assert_allclose(a,b,atol=1.e-13)


def test_lookup_prefix_is_causal():
    x = np.zeros((3,336,4096))
    x[:,:24,0] = 1
    x[:,24:,1] = 1
    teacher = np.where(np.arange(336)<24,2,0)
    sums = accumulate(x,teacher)
    np.testing.assert_array_equal(sums[0,:,0],0)
    query = x[:,24:26].copy()
    query[:,0,0] = -1
    r = select(sums,query)
    np.testing.assert_array_equal(r[0],2)
    np.testing.assert_array_equal(r[1:],0)
    # First copy wins an exact tie, regardless of the magnitudes of the sums.
    sums[1:, :,1,1] = 1000
    np.testing.assert_array_equal(select(sums,query),r)


def test_separate_order_gate():
    ref = dict(pct=dict(joint=86,D=88,Discs=55))
    rows = {k:dict(pct=dict(joint=74,D=86,Discs=53)) for k in ("Lag","Static","Scrambled")}
    rows["Lag"]["pct"]["joint"] = 84
    assert decisions(ref,rows)==dict(useful=True,order=True)
    rows["Static"]["pct"]["joint"] += 1
    assert decisions(ref,rows)==dict(useful=True,order=False)
    rows["Lag"]["pct"]["D"] -= .01
    assert decisions(ref,rows)==dict(useful=False,order=False)
