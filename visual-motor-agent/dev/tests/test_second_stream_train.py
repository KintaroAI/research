import numpy as np
import pytest
from second_stream_train import mask


def test_same_start_then_pause():
    calls = np.repeat([2,1,0],[3,32,5]).astype(np.uint8)
    assert mask("All",calls).all()
    np.testing.assert_array_equal(np.flatnonzero(mask("Steady",calls)),[0,1,2,34])
    with pytest.raises(ValueError):
        mask("Matched",calls)


def test_label_renaming_and_time_causality():
    seq = np.repeat([0,2,1,2],[60,20,40,150]).astype(np.uint8)
    np.testing.assert_array_equal(mask("Steady",seq),mask("Steady",2-seq))
    np.testing.assert_array_equal(mask("Steady",seq[:100]),mask("Steady",seq)[:100])
