import numpy as np
import pytest
from radius_run import policies


def test_equal_radii():
    scores = np.random.default_rng(313).uniform(-1,1,(1000,3))
    guard,radius,ratio,_ = policies(scores,np.full(3,.25))
    np.testing.assert_array_equal(guard,radius)
    np.testing.assert_array_equal(guard,ratio)


def test_narrow_needs_stronger_match():
    x = policies(np.array([[.76,.2,.73],[.99,.1,.78]]),np.array([.015,.12,.23]))
    assert x.tolist()==[[0,0],[2,0],[2,2],[0,0]]


def test_log_penalty():
    x = policies(np.array([[.985,.4,.8]]),np.array([.01,.12,.22]))
    assert x[:,0].tolist()==[0,0,2,0]


def test_degenerate():
    with pytest.raises(ValueError):
        policies(np.ones((3,3)),np.array([.5,0,.12]))
