import numpy as np
import pytest

from smooth_inputs import permute
from smooth_route import changes, eligible


def test_permute_groups_does_not_modify_contents():
    indices = permute(4096,8,371)
    np.testing.assert_array_equal(np.sort(indices),np.arange(4096))
    assert np.all(np.diff(indices.reshape(-1,8),axis=1)==1)
    assert np.all(indices[::8]%8==0)


def test_absolute_change_works_in_both_directions():
    x = np.arange(32,dtype=np.uint8)[:,None,None]
    assert changes(x)==changes(x[::-1])==(1.,8.)
    assert changes(np.full_like(x,250))==(0.,0.)
    with pytest.raises(ValueError):
        changes(x[:-1])


@pytest.mark.parametrize("strict,separate,near,far,ok",[
    (True,False,20,1,True),(False,False,1,3,False),(False,True,1,2,False),
    (False,True,0,0,False),(False,True,1,2.01,True)])
def test_only_exception_needs_continuity(strict,separate,near,far,ok):
    assert eligible(.98 if strict else .8,.98,separate,near,far)==ok
