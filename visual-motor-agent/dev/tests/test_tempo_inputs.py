import numpy as np

from tempo_inputs import N, sample_boards, letters, schedules
from cross_data import render, substitute


def test_clock_and_boundaries():
    d,a = schedules()
    assert d.shape==(29,N,10) and a.shape==(29,N)
    assert (a<d[:,:,0]).all()
    assert set(d[-7:].ravel())=={5,7,9}
    for k,width in ((1,7),(8,6),(14,8)):
        np.testing.assert_array_equal(a[k:k+width,0],np.arange(width))
        assert (d[k:k+width]==width).all()


def test_shift_and_substitution_share_clock():
    b = sample_boards()
    d,a = schedules()
    x = letters(b,d[7],a[7])
    assert x.shape==(224,38,64,64)
    for i in (0,1,7,8,37):
        t = (6+i)//7
        np.testing.assert_array_equal(x[0,i],render(np.roll(b[0],t)))
        np.testing.assert_array_equal(x[N,i],render(substitute(b[N],t)))
