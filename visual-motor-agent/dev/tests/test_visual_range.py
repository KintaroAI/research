import numpy as np
import pytest

from visual_range import scale
from visual_range_audit import oracle, precision
from visual_range_score import ranges


def test_one_range_per_clip_over_time():
    levels = np.array([[10,11,11,12],[255,255,255,255],[0,10,100,255]],np.uint8)
    x = np.broadcast_to(levels[:,:,None,None],(3,4,64,64)).copy()
    y = scale(x)
    np.testing.assert_array_equal(y[:,:,0,0],[[0,128,128,255],[127]*4,[0,10,100,255]])
    np.testing.assert_array_equal(y,oracle(x),strict=True)
    np.testing.assert_array_equal(y[[2,0,1,0]],scale(x[[2,0,1,0]]),strict=True)
    x[0,0,0,0] = 9
    assert scale(x)[0,0,0,1] == 85


def test_nonzero_range_and_offset():
    rng = np.random.default_rng(4)
    x = rng.integers(0,64,(8,4,64,64),dtype=np.uint8)
    np.testing.assert_array_equal(scale(3*x+5),scale(x),strict=True)
    np.testing.assert_array_equal(scale(x),oracle(x),strict=True)
    for z in (x.astype(np.int32),x[:,1:]):
        with pytest.raises(ValueError):
            scale(z)


def test_cpu_precision_bounds():
    x = np.zeros((2,4,64,64),np.int16)
    mask = np.array([True,False])
    def call(maximum):
        return precision(x,np.array([maximum,0]),mask,[1])
    x[0,0,0,:3] = 3
    assert call(819)["selected"]["above_one"]==3
    with pytest.raises(ValueError):
        call(820)
    x[0,0,0,3] = 2
    with pytest.raises(ValueError):
        call(0)
    x[:]=0
    x[0,0,0,0]=4
    with pytest.raises(ValueError):
        call(0)


def test_diagnostics():
    x = np.zeros((2,4,64,64),np.uint8)
    x[0,1::2]=255
    r = ranges(x)
    assert r["mean"].tolist()==r["sd"].tolist()==[127.5,0]
    assert r["levels"].tolist()==[2,1]
    assert r["peak_fraction"].tolist()==[.5,1]
    assert r["step"].tolist()==[255,0]


def test_diagnostic_reports_both_failed_pixel_limits():
    x = np.zeros((2,4,64,64),np.int16)
    x[1,0,0,:4] = 32
    result = precision(x,np.array([1,800]),np.array([False,True]),[0,1],diagnostic=True)
    assert not result["passed"] and result["criteria"]==dict(pixel_fraction=False,pixel_maximum=False,per_clip_score=True)
    assert result["selected"]["maximum"]==32 and result["displayed"]["above_one"]==4
