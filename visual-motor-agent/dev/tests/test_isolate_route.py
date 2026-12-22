"""The nearest reference includes keys from both error classes."""
import numpy as np
import pytest

from isolate_route import isolated, nearest


@pytest.mark.parametrize("agreement,similarity,expected", [
    (0.5,0.25,True), (0.499,0.,False), (1.,0.5,False), (0.7,0.351,False),
    (0.7,0.35,True), (0.91338,0.36053,True), (0.983,0.9313,False),
])
def test_boundaries(agreement,similarity,expected):
    assert isolated(agreement,similarity)==expected


def test_nearest_normalizes_each_key_independently():
    centers = np.array([[0,900],[2,0],[-4,-3]])
    assert nearest(np.array([4,3]),centers)==pytest.approx(.8)
    assert nearest(np.zeros(2),centers)==0.
