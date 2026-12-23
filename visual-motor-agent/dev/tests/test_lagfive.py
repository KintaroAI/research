import numpy as np

from lagfive import groups, masks, timeline


def test_supplier_lags_only_feedback_and_keeps_initial_conditions():
    x = np.ones((5,5,2), np.float32)
    x[0,2] = .9
    x[1,4] = .75
    x[2,3] = .7
    immediate, delayed, decisions = timeline(x, "Quarter")
    assert decisions.tolist() == [2,2,3,3,3]
    assert immediate.tolist() == [0,2,2,3,3]
    assert delayed.tolist() == [0,0,2,2,3]
    x[3,4] = 0
    updated, lag, _ = timeline(x,"Quarter")
    assert updated[-1] == 4
    assert np.array_equal(updated[:-1],immediate[:-1])
    assert np.array_equal(lag,delayed)


def test_greedy_returns_to_lowest_index_on_ties():
    x = np.ones((3,5,2),np.float32)
    x[0,1] = 0
    assert timeline(x,"Greedy")[0].tolist() == [0,1,0]


def test_short_excursions_and_first_target_boundary():
    labels = np.zeros(64,np.uint8)
    labels[[9,24]] = 1
    windows = masks(labels)
    assert windows["pure"].tolist() == [False,False,False,False,True]
    assert windows["target"].tolist() == [True,False,False,False,False]
    assert windows["context"].tolist() == [False,True,True,True,False]
    pixels = np.zeros((5,5))
    pixels[:,1] = [0,.5,1,.25,.5]
    a = np.ones(5,np.uint8)
    b = np.zeros(5,np.uint8)
    result = groups(pixels,a,b,windows,2)
    assert result["all"] == dict(count=3,changed=3,immediate=500,delayed=0,best=0)
    assert result["context"]["immediate"] == 1000
