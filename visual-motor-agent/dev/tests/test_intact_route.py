import numpy as np
import pytest

from intact_route import compatibility


def test_compatibility_adds_no_recruitment_or_holds():
    before = dict(writes=np.array([0,3,3,3],np.uint8),promoted=np.zeros(4,bool))
    after = compatibility(before)
    for k in before:
        np.testing.assert_array_equal(after[k],before[k])
    for k in ("cede","requests","held"):
        np.testing.assert_array_equal(after[k],np.zeros(4,bool),strict=True)
    with pytest.raises((AssertionError,ValueError,RuntimeError),match="Unknown specialist"):
        compatibility(dict(writes=np.array([4],np.uint8)))
