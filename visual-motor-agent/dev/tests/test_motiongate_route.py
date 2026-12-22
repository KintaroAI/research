"""Matching the parent's concentration can exclude legitimate motion."""
import numpy as np
import pytest

from motiongate_route import Agreement


def test_tight_reference():
    guard = Agreement(2)
    for i in range(32):
        guard.record(np.array([.8,.6*(-1)**i],np.float32))
    length,required = guard.compare(np.array([9.,0.]),10)
    assert length==pytest.approx(.8)
    assert required==pytest.approx(.9)
    assert guard.length==0
