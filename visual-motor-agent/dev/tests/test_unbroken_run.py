import numpy as np

from unbroken_run import WORLDS,handoffs,indices,marks,score


def test_no_wrap_across_start():
    assert indices(0,38).tolist()==list(range(7))
    assert indices(35,38).tolist()==[35,36,37,0,1,2,3]
    for first in (0,3,11,59):
        for j,t in enumerate(indices(first,60)):
            visible = (np.arange(32)+t-first)%60
            assert visible.min()==j and visible.max()==j+31


def test_vote_never_uses_a_later_window():
    x = np.zeros(24,bool)
    x[10:] = True
    _,_,last,seven = marks(x)
    assert last.argmax()==4 and seven.argmax()==7
    np.testing.assert_array_equal(marks(x[:15]),marks(x)[:,:9],strict=True)


def test_handoffs_use_last_observation_and_no_crossing():
    labels = np.repeat([2,0,1,2],[75,150,100,7]).astype(np.uint8)
    pace = (labels+1)%3
    chosen = labels[37:].copy()
    chosen[75-37:75-37+9] = 2
    lags,groups = handoffs(labels,pace,chosen)
    assert lags==[9,0,-1] and groups==[[-1],[9],[0]]


def test_permutation_is_fixed_by_pure_examples():
    labels = np.repeat([2,0,1],100).astype(np.uint8)
    translated = (labels[37:]+1)%3
    held = {w:np.full(120,(i+1)%3) for i,w in enumerate(WORLDS)}
    a = score(labels,labels,translated,held,False)
    assert a["passed"] and a["mapping"]==[1,2,0] and a["first"]==[38,101,201]
    assert np.array(a["mixed"]).sum()==62 and a["changes"]==2
    assert not score(labels,labels,translated,held,True)["passed"]
