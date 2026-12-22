import numpy as np

from arrivals_inputs import PAIRS,START,STRIDE,WIDTH,orders,packed
from arrivals_route import decision


def test_same_images_and_independent_join():
    order = orders()
    real = order[::2]
    np.testing.assert_array_equal(real.ravel(),np.arange(START,START+PAIRS*WIDTH))
    np.testing.assert_array_equal(np.sort(order[1::2],axis=1),real)
    assert (np.diff(order.reshape(-1,8),axis=1)==1).all()
    samples = np.arange(31+START+PAIRS*WIDTH,dtype="<u2").view(np.uint8).reshape(-1,2)
    frames = packed(samples,order)
    assert len(frames)==2*PAIRS*STRIDE+31
    for j,index in enumerate(order):
        p = j*STRIDE
        np.testing.assert_array_equal(frames[p:p+31],samples[:31])
        np.testing.assert_array_equal(frames[p+31:p+31+WIDTH],samples[31+index])
        assert (frames[p+31+WIDTH:p+STRIDE]==samples[index[-1]+31]).all()


def test_relaxation_remains_strict_on_ties():
    assert decision(True,.8,.99,True,1,1,1)==(False,False)
    assert decision(True,.8,.99,True,1,1.5,1)==(True,False)
    assert decision(True,.8,.99,True,1,1.5,2)==(False,False)
    assert decision(True,.8,.99,False,1,1.5,1)==(False,False)
