"""Task 00297. Challenge the independent history, policy and score checks."""
import numpy as np
import pytest

import crossing_check as C


def decide(cue,winners):
    observed = np.asarray(cue,np.uint8)[None,None]
    costs = np.array([[1,1] if w<0 else [w,1-w] for w in winners])[None,None]
    return dict(zip(C.NAMES,C.routes(observed,costs,observed)[0,0].tolist(),strict=True))


def test_provisional_retracts_after_two_wins_without_changing_four_win_state():
    cue = [0,1,1,0,0]
    rows = decide(cue,[1,1,0,0,0])
    assert rows["One"]==[0,1,1,0,0]
    assert rows["Two"]==rows["Supported"]==[0,0,1,1,0]
    assert rows["Provisional"]==[0,0,1,0,0]
    assert rows["Delayed"]==rows["Four"]==[0]*5
    assert rows==decide(cue,[1,1,0,0,1])


def test_tie_clears_streak_and_late_support_does_not_activate_shortcut():
    paths = decide([0,0,1,1,1,1,1,1],[1,1,1,-1,1,1,1,0])
    assert paths["Supported"]==[0,0,0,0,0,0,1,1]
    assert paths["Four"]==[0]*8
    assert paths["One"]==[0]+[1]*7
    assert paths["Two"]==[0,0]+[1]*6


def test_delayed_uses_the_cue_eight_steps_before_each_reveal():
    paths = decide([0,1,1]+[0]*9,[0]*8+[1,1,0,0])
    assert paths["Delayed"]==[0]*10+[1,0]
    assert paths["Provisional"]==[0]*12


def test_replay_rejects_an_old_page_or_target_from_a_different_visit():
    actions = np.array([[0,1,1,0,0],[1,0,0,1,1]],np.uint8)
    index = np.arange(40).reshape(2,4,5)
    data = dict(index=index,actual=actions,base=actions)
    pages = np.empty((2,4,5,16),np.uint8)
    pages[:,:,0] = C.opening()
    for t in range(1,5):
        for i in range(2):
            pages[i,:,t] = C.actions(pages[i,:,t-1])[:,actions[i,t-1]]
    past = np.lib.stride_tricks.sliding_window_view(np.pad(actions,((0,0),(3,0)),mode="edge"),3,axis=1)
    prior = np.repeat(past[:,None,:5],4,axis=1)
    flat = pages.reshape(-1,16)
    windows = C.histories(flat,prior.reshape(-1,3))
    targets = C.actions(flat)
    C.replay(data,windows,targets)
    windows[index[0,3,4],0] = 0
    with pytest.raises(AssertionError):
        C.replay(data,windows,targets)
    targets[index[1,2,-1],1] = 0
    with pytest.raises(AssertionError):
        C.replay(data,C.histories(flat,prior.reshape(-1,3)),targets)


def test_recovery_cannot_cross_the_next_boundary_or_count_the_initial_visit():
    base = np.array([[0,0,1,1,0,0,0,1]])
    route = np.array([[[0,0,0,1,1,1,0,0],[1]*8]])
    counts = C.readings(route,base,np.ones_like(route))
    assert counts["lag"]==.75 and counts["recovered"]==counts["within100"]==4
    assert counts["unresolved"]==2 and counts["first_misses"]==3
    assert counts["misses"]==8 and counts["switches"]==1


def test_costs_and_misses_check_both_counterfactuals():
    boards = C.opening()
    truth = C.actions(boards)
    frames = C.cross_data.render(truth)
    delta = frames[:,None].astype(float)-frames[:,:,None]
    cache = dict(boards=boards,pixels=frames,costs=(delta**2).mean((-2,-1))/255**2,
                 miss=(truth[:,None]!=truth[:,:,None]).sum(-1))
    C.outcomes(cache)
    cache["miss"][2,0,1] += 1
    with pytest.raises(AssertionError):
        C.outcomes(cache)
    cache["miss"][2,0,1] -= 1
    cache["costs"][2,1,0] *= 2
    with pytest.raises(AssertionError):
        C.outcomes(cache)
