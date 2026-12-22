"""Task 00302. The update layout and its independent structural reference."""
import os
from pathlib import Path

import numpy as np
import pytest

import vectors_train as V
from vectors_check import expected
from vectors_eval import reconstruct


def test_masks_do_not_depend_on_history_or_sampling_order():
    _,net = V.initial(Path(os.environ.get("VISION", str(Path.home()/"data/research/visual-motor-agent/exp_00222"))),"cpu")
    masks = {name:V.indices(name,net) for name in V.ARMS}
    for name,mask in masks.items():
        np.testing.assert_array_equal(mask,expected(name,net),strict=True)
        assert len(mask)==(V.WIDTH if name=="Full" else V.PRIVATE)
        assert (mask[1:]>mask[:-1]).all()
    assert not np.array_equal(masks["Vectors"],masks["Random"])
    with pytest.raises(ValueError):
        V.indices("Unknown",net)


def test_implicit_address_and_private_value_sizes():
    assert V.PRIVATE*4==63232
    assert V.WIDTH*4==10796800
    ids = np.array([0,3],np.int64)
    base = np.zeros(5,np.float32)
    actual = reconstruct(base,ids,np.array([1,2],np.float32))
    assert actual.tolist()==[1,0,0,2,0] and not base.any()
