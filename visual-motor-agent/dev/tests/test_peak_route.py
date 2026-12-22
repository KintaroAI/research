import numpy as np

from peak_route import peak
from smooth_route import changes, eligible


def test_abrupt_change_inside_block():
    images = np.zeros((32,3,3),np.uint8)
    images[16:] = 255
    near,far = peak(images)
    assert near==255 and far==85
    assert eligible(.8,.99,True,*changes(images))
    assert not eligible(.8,.99,True,near,far)


def test_earlier_differences_are_excluded():
    images = np.zeros((32,3,3),np.uint8)
    images[:7] = 255
    assert peak(images)==(0,7*255/24)


def test_consistent_change():
    images = np.arange(32,dtype=np.uint8)[:,None,None]
    assert peak(images)==(1,8)
