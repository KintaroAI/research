"""Task 00303. Independent physical schedules, clocks and rollout verification."""
import numpy as np
import pytest

import interval_check as C


@pytest.mark.parametrize("name,n,two,missing",[
    ("Four",256,256,0),("Six",384,384,0),("Eight",512,448,64),("Ten",640,192,448),
    ("Alternating",4096,0,768),("Jitter",3572,1113,182)])
def test_complete_observations_and_fallback_counts(name,n,two,missing):
    board,widths,age = C.schedule(name)
    assert len(board)==n and board[0]==0 and board[-1]==63
    x,y = C.physical(widths,age)
    period,omitted,jumps,overdue = C.timing(x)
    assert not period[0].any() and (jumps[0]==-1).all()
    assert (period[1]>0).sum()==two and (period[2]>0).all()
    assert not omitted[:2].any() and omitted[2].sum()==missing
    assert overdue.sum()==(164 if name=="Jitter" else 0)
    if name in C.FIXED:
        np.testing.assert_array_equal(jumps[2],y)


def test_age_cap_and_future_independence():
    # The last two complete displays both lasted five frames, the current one
    # has already lasted nine. Changing the next display cannot alter timing.
    durations = np.array([[7,7,7,7,5,5,9,9,9],[7,7,7,7,5,5,9,5,5]])
    history,truth = C.physical(durations,[8,8])
    np.testing.assert_array_equal(history[0],history[1])
    assert not np.array_equal(truth[0],truth[1])
    period,missing,jumps,overdue = C.timing(history)
    assert overdue.all() and not missing.any() and (period[1:]==5).all()
    np.testing.assert_array_equal(jumps[1:],np.tile([1]*5+[2]*3,(2,2,1)))


def test_three_visible_pages_are_insufficient_for_two_even_if_the_oldest_looks_complete():
    x = np.repeat(np.array([[0,1,2]],np.uint8),8,axis=1)
    period,missing,jumps,_ = C.timing(x)
    assert period[:,0].tolist()==[0,0,8]
    assert missing[:,0].tolist()==[False,False,True]
    assert (jumps[1]==-1).all() and (jumps[2]==1).all()
    # A single changed pixel creates a boundary in a real input.
    pixels = np.zeros((1,24,64,64),np.uint8)
    pixels[:,:,23,17] = x
    np.testing.assert_array_equal(C.timing(pixels)[0],period)


def test_input_and_target_use_the_same_current_grid():
    starts = C.starts()
    assert np.unique(starts,axis=0).shape==(64,16)
    board,widths,age = C.schedule("Four")
    history,future = C.physical(widths,age)
    for rule in ("A","D"):
        x,y = C.observed(rule,starts,board,history,future)
        np.testing.assert_array_equal(x[:,-1],starts[board])
        target = starts[board]
        for _ in range(2):
            target = np.roll(target,1,axis=-1) if rule=="A" else C.cross.NEXT[target]
        np.testing.assert_array_equal(y[:,7],C.IDS[target])


def test_independent_reader_rejects_wrong_selection_or_continuation(monkeypatch):
    # Each candidate is given the same visible glyph. The saved route is
    # checked against the evidence separately from output equality.
    board,widths,age = C.schedule("Four")
    hist,future = C.physical(widths,age)
    clock = C.timing(hist)
    x,_ = C.observed("A",C.starts(),board,hist,future)
    n = len(x)
    loss = np.ones((2,64,2,2),np.float32)
    images = np.zeros((2,64,2,3,64,64),np.uint8)
    labels = np.full((2,64,2,3,16),C.F.BLANK,np.uint8)
    book = None,loss,images,labels
    data = dict(A_period=clock[0],A_missing=clock[1],A_jumps=clock[2],
                A_loss=np.ones((3,n,2,2),np.float32),A_route=np.zeros((3,n),np.uint8),
                A_guesses=np.full((3,n,8,16),C.F.BLANK,np.uint8),
                A_sample=np.zeros((3,10,8,64,64),np.uint8))
    monkeypatch.setattr(C,"forecasts",lambda *args:(loss[0],np.zeros((64,2,8,64,64),np.uint8)))
    monkeypatch.setattr(C,"compare_inputs",lambda *args:None)
    monkeypatch.setattr(C,"glyphs",lambda x:np.full((*x.shape[:-2],16),C.F.BLANK,np.uint8))
    args = data,"A",board,x,clock,book,None,None
    C.validate(*args)
    data["A_route"][2,0] = 1
    with pytest.raises(AssertionError):
        C.validate(*args)
    data["A_route"][2,0] = 0
    data["A_guesses"][2,-1,7,0] = 1
    with pytest.raises(AssertionError):
        C.validate(*args)


def test_timing_and_content_are_disjoint_counts_across_both_rules():
    board,widths,age = C.schedule("Alternating")
    x,y = C.physical(widths[:1],age[:1])
    clock = C.timing(x)
    trials = []
    for expert,rule in enumerate(("A","D")):
        truth = np.full((1,8,16),expert,np.uint8)
        guess = np.stack([truth]*3)
        guess[:,0,6,1] = 2
        guess[:,0,0,:2] = 2
        trials.append((guess,np.full((3,1),expert),truth))
    result = C.recount(trials,clock,widths[:1],y,2)
    assert result["covered"]==result["wrong_period"]==1 and result["wrong_timing"]==3
    assert result["misses_right_timing"]==4 and result["misses_wrong_timing"]==2
    assert result["misses_fallback"]==0 and result["joint"]==dict(correct=15,total=16)
    fallback = C.recount(trials,clock,widths[:1],y,1)
    assert fallback["covered"]==0 and fallback["misses_fallback"]==6


def test_regular_and_irregular_transfer_boundaries_are_inclusive():
    def score(correct):
        return dict(A=dict(horizons=[correct]*8,total=100),D=dict(horizons=[correct]*8,total=100),
                    joint=dict(correct=95,total=100))
    rows = {key:dict(Raw=score(96),Two=score(95),One=score(94)) for key in C.WORLDS}
    rows["Ten"]["One"] = score(100)
    assert C.decisions(rows)==(True,True)
    rows["Jitter"]["Raw"] = score(97)
    assert C.decisions(rows)==(True,False)
    rows["Ten"]["One"] = score(99)
    assert C.decisions(rows)==(False,False)
