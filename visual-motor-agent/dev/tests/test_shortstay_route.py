import numpy as np
import pytest

from shortstay_route import retained, screen


@pytest.mark.parametrize("length,total,gain",[(7,0,0),(31,0,0),(32,8,8),(63,8,8),(64,32,0),(96,64,0)])
def test_earlier_promotion_does_not_count_twice(length,total,gain):
    keep,extra = retained(np.array([4],np.uint8),np.zeros(length,np.uint8))
    assert keep.sum()==total and extra.sum()==gain
    assert keep[:total].all()


def test_no_change_to_inherited_tail():
    keep,extra = retained(np.full(442,3,np.uint8),np.r_[np.full(12,3),4].astype(np.uint8))
    assert not keep.any() and not extra.any()


def test_retain_after_interruption_and_veto_mixed_window():
    writes = np.r_[np.full(31,0),4,np.full(32,1)].astype(np.uint8)
    keep,_ = retained(np.array([4],np.uint8),writes)
    np.testing.assert_array_equal(np.flatnonzero(keep),np.arange(32,40))
    labels = np.r_[np.full(32,4),np.full(32,2)]
    assert screen(np.array([4],np.uint8),writes,labels)["unsafe"]==8
