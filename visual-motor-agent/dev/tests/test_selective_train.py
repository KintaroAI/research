import numpy as np
import pytest
import selective_train as S


def test_first_window_and_last_change():
    labels = np.r_[np.ones(6),np.zeros(32),np.ones(32)]
    np.testing.assert_array_equal(np.flatnonzero(S.pure(labels)),[0,32])
    labels[6] = 1
    np.testing.assert_array_equal(np.flatnonzero(S.pure(labels)),[32])


def test_counts_by_writer_and_checkpoint_and_immutability():
    choose = np.repeat(np.arange(3,dtype=np.uint8),21)
    keep = np.arange(len(choose))%3==0
    ends = (50,60,90,100)
    mask = S.matched(choose,keep,ends)
    np.testing.assert_array_equal(mask,S.matched(choose,keep,ends))
    assert not np.array_equal(mask,keep)
    for t in ends:
        for k in range(3):
            rows = (choose==k)&(np.arange(len(choose))<t-37)
            assert np.sum(mask&rows)==np.sum(keep&rows)
    assert (choose==np.repeat(np.arange(3),21)).all()
    assert (keep==(np.arange(63)%3==0)).all()


def test_no_mixed_or_no_pure_and_empty_slot():
    x = np.zeros(16,np.uint8)
    for fill in (True,False):
        keep = np.full(16,fill)
        np.testing.assert_array_equal(S.matched(x,keep,(53,)),keep)
    with pytest.raises(ValueError):
        S.matched(x,keep,(51,49,53))
