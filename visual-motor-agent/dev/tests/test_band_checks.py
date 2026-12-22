"""Edge cases in the independent two-signal controller audit."""
from copy import deepcopy

import numpy as np
import pytest

import band_checks as C
import band_data
import band_model


@pytest.mark.parametrize("test", [False, True])
def test_all_seeded_pixels_and_shuffle(test):
    kinds = band_data.kinds(test)
    strips = band_data.strips(test)
    right = C.verify_strips(strips,kinds,test)
    for i in range(3):
        np.testing.assert_array_equal(right[i],band_model.brighter_right(strips[i]))
    strips[2,-1,0,1] ^= 1
    with pytest.raises(ValueError,match="pixels"):
        C.verify_strips(strips,kinds,test)


def test_signed_exact_threshold():
    assert C.favored([40,10,40,18],2,True) == 2
    assert C.favored([40,18,40,10],2,True) == -1
    assert C.favored([40,18,40,10],2,False) == 2
    assert C.favored([40,10,40,17],2,True) is None
    assert C.favored([31,0,32,32],2,True) is None
    assert C.favored([32,0,32,32],2,True) == 2


def test_live_calibration_reads_active_error_only():
    # Each new record is counted only if the chosen route meets the bound.
    n = 6003
    match = np.full(n,-1)
    event = match.copy()
    event[3] = 0
    match[4:] = 0
    frozen = np.zeros(n)
    spare = np.full(n,.1)
    spare[36:40] = .2
    right = np.zeros(n,bool)
    right[:36] = True
    right[6000:] = True
    frozen[6000:] = .2
    rows,snap,short = C.replay(match,frozen,spare,.1,right,True,event=event)
    assert snap[6000]["band"]["counts"] == {0:[5960,0,32,32]}
    assert snap[n]["band"] == snap[6000]["band"]
    assert np.flatnonzero(short).tolist() == [6001]
    assert rows["route"][-3:].tolist() == [-1,-1,0]
    assert rows["learnslot"][-3:].tolist() == [0,0,0]
    assert rows["learnslot"][:4].tolist() == [0]*4


@pytest.mark.parametrize("rows,enabled,both", [(5999,True,True),(6000,False,True),
                                                (6000,True,True),(6000,True,False)])
def test_cutoff_first_two_and_unrelated_key(rows,enabled,both):
    snapshot = dict(rows=rows,active={0:-1,3:3},streaks={0:0,3:0},
                    band=dict(counts={0:[40,10,40,18],3:[0,0,100,80]},first={0:False,3:False}))
    original = deepcopy(snapshot)
    match = [0,3,0,0,0,0]
    f = [.2]*len(match)
    s = [.02]*len(match)
    right = np.array([both,True,True,True,True,True])
    order = range(len(match))
    got,_,short = C.replay(match,f,s,.1,right,enabled,snapshot=snapshot,order=order)
    fast = rows >= 6000 and enabled and both
    assert got["route"].tolist() == ([-1,3,-1,0,0,0] if fast else [-1,3,-1,-1,-1,0])
    assert np.flatnonzero(short).tolist() == ([2] if fast else [])
    strips = np.zeros((len(match),2,64),np.uint8)
    strips[right,:,32:] = 1
    strips[~right,:,:32] = 1
    np.testing.assert_array_equal(got["route"],
        band_model.follow(strips,enabled,snapshot,order,match,f,s,.1))
    assert snapshot == original


def test_low_or_tied_feedback_resets_evidence():
    snapshot = dict(rows=63000,active={0:0},streaks={0:1},
                    band=dict(counts={0:[32,0,32,32]},first={0:True}))
    got,_,short = C.replay([0]*5,[.2,.01,.01,.01,.01],[.2,.2,.1,.2,.2],
                            .1,[False]*5,True,snapshot=snapshot,order=range(5))
    assert got["streak"].tolist() == [0,1,0,1,0]
    assert got["after"].tolist() == [0,0,0,0,-1]
    assert np.flatnonzero(short).tolist() == [4]
