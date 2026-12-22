"""Task 00293. The two movies can differ in feedback only after the outcome."""
from types import SimpleNamespace

import numpy as np

import provisional_media as M


def sample():
    rows = {}
    for key in M.CASES:
        long = key == "long"
        predicted = np.zeros((1,len(M.ARMS),8),np.uint8)
        predicted[0,M.TWO,2:6] = 1
        predicted[0,M.PROV,2:6 if long else 3] = 1
        if long:
            predicted[0,M.FOUR,4:6] = 1
        truth = np.zeros((1,8),np.uint8)
        rows[key] = SimpleNamespace(index=truth,truth=truth,route=predicted,after=np.roll(predicted,-1,axis=2),
                                    noise=np.arange(8)[None] < (4 if long else 2),right=1-truth,
                                    duration=np.arange(1,9)[None])
    return rows


def test_matched_bursts_and_savings():
    data = sample()
    assert M.select(data) == (0,0)
    short,long,_ = M.costs(data)
    assert (short.saving,short.time,short.tally) == (48,15,(1,0,0))
    assert (long.saving,long.time,long.tally) == (0,0,(0,1,0))


def test_feedback_and_truth_hidden_until_reveal():
    data = sample()
    images = np.array([61,95],np.uint8)[:,None,None,None]*np.ones((2,1,64,64),np.uint8)
    for reveal in (False,True):
        frame = M.event(data,(images,images+1),0,0,2,reveal).image
        for j,v in enumerate((61,95,62,96,62)):
            x = 96+368*j
            assert bool((np.asarray(frame.crop((x,344,x+256,600))) == v).all()) == (j<2 or reveal)
