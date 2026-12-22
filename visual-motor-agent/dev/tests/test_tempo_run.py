import numpy as np
import pytest

from tempo_run import BLOCKS, N, ORDERS, WORLDS, proposals, stats, summary


def test_each_display_once():
    for order in ORDERS:
        stream = np.concatenate([BLOCKS[k] for k in order])
        np.testing.assert_array_equal(np.sort(stream),np.arange(3*N))
        assert (stream[-N//2:]//N==1).all()


def test_offset_and_majority():
    x = np.zeros((1,3,7,2))
    x[0,0,:3,0] = 1
    x[0,1,-4:,1] = 1
    x[0,2,:,0] = .5
    flags = proposals(x,.5)
    assert flags.shape==(1,8,3)
    np.testing.assert_array_equal(flags[0,0],[True,False,False])
    np.testing.assert_array_equal(flags[0,-1],[False,True,False])
    with pytest.raises(ValueError):
        proposals(x*np.nan,.5)


def test_within_group_limit():
    labels = np.repeat(np.arange(3),N)
    writers = (labels+1)%3
    reads = {w:np.full(100,(j+1)%3) for j,w in enumerate(WORLDS)}
    writers[0] = 2
    assert stats(labels,writers,reads)["passed"]
    writers[2] = 2
    assert not stats(labels,writers,reads)["passed"]


def test_tied_zero_does_not_advance():
    perfect = dict(correct=[N]*3,passed=True)
    bad = dict(correct=[0]*3,passed=False)
    assert not summary([[[perfect]*8]*6]*29)["advance"]
    assert summary([[([bad]*7+[perfect])]*6]*29)["advance"]
