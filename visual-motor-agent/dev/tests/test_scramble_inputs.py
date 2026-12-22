import numpy as np
import pytest

from scramble_inputs import LENGTH, trials


def test_matched_prefix_and_multiset():
    data = np.random.default_rng(21).integers(256,size=(31+LENGTH+100,16),dtype=np.uint8)
    (a,x,p),(b,y,q) = trials(data)
    assert (a,b)==("Ordered","Random")
    np.testing.assert_array_equal(x,data[:len(x)])
    np.testing.assert_array_equal(y[:31],x[:31])
    np.testing.assert_array_equal(y[31:],x[q["order"]+31])
    np.testing.assert_array_equal(np.sort(q["order"]),p["order"],strict=True)
    assert (p["order"]!=q["order"]).sum()>4000
    with pytest.raises(ValueError):
        list(trials(x[:-1]))
