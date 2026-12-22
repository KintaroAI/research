import numpy as np

from centering_model import contrast
from spread_inputs import feature


def test_constant_background():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(2,6,64,4,4))
    bias = rng.normal(size=(2,1,64,4,4))
    a,f = contrast(z)
    b,g = contrast(z+bias)
    assert not f.any() and not g.any()
    np.testing.assert_array_equal(a[0],feature(z))
    assert not np.allclose(a[0],b[0])
    np.testing.assert_allclose(a[1:],b[1:],atol=1.e-13)
    np.testing.assert_allclose(np.linalg.norm(a,axis=-1),1)


def test_zero_change():
    z = np.broadcast_to(np.arange(16).reshape(4,4),(2,6,64,4,4))
    a,f = contrast(z)
    assert not f[0].any() and f[1:].all()
    np.testing.assert_array_equal(a[1],a[0])
    np.testing.assert_array_equal(a[2],a[0])


def test_reversing_clip_order():
    z = np.random.default_rng(2).normal(size=(3,6,64,4,4))
    forward,_ = contrast(z)
    backward,_ = contrast(z[:,::-1])
    x = backward.reshape(3,3,64,64).swapaxes(-1,-2)
    np.testing.assert_allclose(forward,x.reshape(3,3,-1),atol=1.e-13)
