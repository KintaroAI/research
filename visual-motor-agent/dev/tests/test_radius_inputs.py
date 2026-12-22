import numpy as np
import pytest
from radius_inputs import world


@pytest.mark.parametrize("i",[0,31,32,63])
def test_motion_boundary(i):
    discs = np.broadcast_to(np.arange(16000,dtype=np.uint8)[:,None,None],(16000,64,64))
    x,record = world(i,discs)
    labels,cut = record["labels"],record["cut"]
    assert x.shape==(len(labels),64,64)
    if i<32:
        assert cut==-1 and len(labels)==3000 and not (labels==1).any()
    else:
        assert len(labels)==3500 and (labels==1).sum()==500
        assert cut>=1200 and labels[cut-1]!=labels[cut+500]
        assert (labels[cut:cut+500]==1).all()
        assert not np.diff(labels[1199:cut]).any()
        np.testing.assert_array_equal(x[cut:cut+500],discs[500*(i-32):500*(i-31)])
    assert np.diff(np.flatnonzero(np.diff(labels))).min()>=56
