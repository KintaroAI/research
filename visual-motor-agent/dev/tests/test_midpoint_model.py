"""Task 00299. Physical time, current copies and novel display intervals."""
import numpy as np
import pytest

from midpoint_model import cadence, pages, read, times
import cross_data


def test_unchanged_duration_matches_archive():
    for rule in ("A","D"):
        h,y = pages(rule,7)
        r = cross_data.exam(rule)
        np.testing.assert_array_equal(h,r["history"],strict=True)
        np.testing.assert_array_equal(y,r["future"],strict=True)
        for d in (5,9):
            h,y = pages(rule,d)
            for a in range(d):
                assert np.all(h[a,:,-a-1:]==h[a,:,-1:])
                assert not np.any(h[a,:,-a-2]==h[a,:,-1])
                if d-a<=8:
                    assert not np.any(h[a,:,-1]==y[a,:,d-a-1])


def test_trigger_from_pixels_only():
    x = np.zeros((6,24,64,64),np.uint8)
    for i,starts in enumerate(([1,10,19],[5,13,21],[2,9,16,23],[5,12,20],[13,18],[17,20,23])):
        for j in starts:
            x[i,j:,0,0] += 1
    p,a = cadence(x)
    assert p.tolist()==[9,8,7,0,0,0]
    assert a.tolist()==[4,2,0,0,0,0]
    with pytest.raises(ValueError):
        cadence(x[:,:20])


def test_representatives_for_multiple_intervals():
    p = np.array([7,7,5,0,8],np.uint8)
    a = np.array([0,0,4,0,1],np.uint8)
    c = np.array([0,3,0,0,2],np.uint8)
    t = times(p,a,c)
    assert t[0].tolist()==[0]*6+[8,8]
    assert t[1].tolist()==[0]*6+[7,7]
    assert t[2].tolist()==[3]*5+[8]*3
    assert t[3].tolist()==list(range(1,9))
    assert t[4].tolist()==[0]*6+[8,8]
    x = np.zeros((5,24,1,1),np.uint8)
    y = np.broadcast_to(np.arange(1,9)[None,:,None,None],(5,8,1,1))
    np.testing.assert_array_equal(read(x,y,t)[:,:,0,0],t)
