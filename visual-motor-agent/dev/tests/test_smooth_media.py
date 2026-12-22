import numpy as np
import pytest

import smooth_media as M


def test_last_24_images_against_same_window_at_both_lags():
    f = np.arange(80,dtype=np.uint8)[:,None,None]
    f[43] = 255
    one,eight = M.distances(f,12)
    assert one.shape==eight.shape==(24,)
    np.testing.assert_array_equal(one,np.ones(24))
    np.testing.assert_array_equal(eight,np.full(24,8))
    assert M.distances(f,13)[0,-1]==255-42
    assert M.distances(f,14)[0,-1]==255-44
    with pytest.raises(ValueError):
        M.distances(f,0)


def test_motion_can_only_block_the_exception_and_is_strict():
    assert M.decision(.98,.98,.91,1,0)=="Standard"
    assert M.decision(.75,.98,.40,0,1)=="Geometry"
    assert M.decision(.75,.98,.30,0,0)=="Motion"
    assert M.decision(.75,.98,.30,.5,1)=="Motion"
    assert M.decision(.75,.98,.30,.5,1.01)=="Exception"


def test_motion_must_be_from_recorded_block():
    f = np.zeros((63,1,1),np.uint8)
    fields = ("requests","isolated","cede","rejected")
    data = {k:np.zeros(32,bool) for k in fields}
    data["requests"][:] = True
    data["isolated"][-1] = data["rejected"][-1] = True
    for k,v in dict(agreement=.9,required=.98,cosine=.4,near=0,far=0).items():
        data[k] = np.r_[np.full(31,-1.),v]
    assert M.checks(data,f)[32].reason=="Motion"
    data["far"][-1] = 1.
    with pytest.raises(AssertionError):
        M.checks(data,f)


def test_late_release_included_without_sampling_intermediate_rejections():
    r = M.SimpleNamespace(when=139,rows={43:1,75:2,107:3,139:4})
    assert M.selected(r)==[1,2,4]
    r.when = None
    assert M.selected(r)==[1,2]
