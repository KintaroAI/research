import numpy as np
import pytest

from reassign_run import decisions


def test_switch_edges_and_two_mixed_regions():
    labels = np.repeat([0,2,0],33)
    old = np.zeros(68,np.uint8)
    new = np.full_like(old,2)
    patch,blind = decisions(old,new,labels)
    np.testing.assert_array_equal(np.flatnonzero(patch!=old),[0,1,33,34,66,67])
    np.testing.assert_array_equal(blind,new,strict=True)
    np.testing.assert_array_equal(decisions(old,new,labels*0)[1],blind,strict=True)


def test_no_recruitment_and_no_skipping():
    a = np.ones(2,np.uint8)
    labels = np.ones(33,np.uint8)
    np.testing.assert_array_equal(decisions(a,a,labels),np.stack((a,a)),strict=True)
    with pytest.raises(ValueError):
        decisions(a,a*3,labels)


def test_short_periods_never_override_guard_in_patch():
    a = np.arange(69,dtype=np.uint8)%3
    b = (a+1)%3
    labels = np.arange(100)//24
    np.testing.assert_array_equal(decisions(a,b,labels),np.stack([a,b]),strict=True)
