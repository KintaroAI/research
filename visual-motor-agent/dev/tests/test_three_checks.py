"""Task 00290. Check the three-cue reference apart from the production router."""
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import band_checks as C
import band_model


def saved(streak=0,support=False):
    return dict(rows=6000,active={0:-1,3:3},streaks={0:streak,3:0},
                band=dict(counts={0:[32,0,32,32],3:[0,0,99,60]},first={0:support,3:False}))


def test_prior_required_only_for_three():
    C.validate(2,None)
    C.validate(3,Path("previous"))
    with pytest.raises(ValueError):
        C.validate(3,None)
    with pytest.raises(ValueError):
        C.validate(2,Path("previous"))


@pytest.mark.parametrize("prefix",list(product([False,True],repeat=3)))
def test_first_three_support_cannot_slide(prefix):
    before = saved()
    match = [0,3,0,-1,0,0,0]
    f,s = [.2]*7,[.02]*7
    right = np.array([prefix[0],False,prefix[1],False,prefix[2],True,True])
    rows,_,quick = C.replay(match,f,s,.1,right,True,snapshot=before,order=range(7),required=3)
    assert rows["route"].tolist() == [-1,3,-1,-1,-1,0 if all(prefix) else -1,0]
    assert np.flatnonzero(quick).tolist() == ([4] if all(prefix) else [])
    assert rows["learnslot"].tolist() == [0,3,0,-1,0,0,0]
    strips = np.zeros((7,2,64),np.uint8)
    strips[right,:,32:] = 1
    strips[~right,:,:32] = 1
    actual = band_model.follow(strips,True,before,range(7),match,f,s,.1,wins=3)
    np.testing.assert_array_equal(rows["route"],actual)
    assert before == saved()


def test_calibration_checkpoint_and_resume():
    # Recruit slot 0, observe it for 32 low errors, then return to frozen.
    n = 6002
    match = np.full(n,-1)
    event = match.copy()
    event[3] = 0
    match[4:] = 0
    f,s = np.zeros(n),np.full(n,.05)
    s[36:40] = .2
    right = np.zeros(n,bool)
    right[:36] = right[6000:] = True
    f[6000:] = .3
    _,snaps,short = C.replay(match,f,s,.1,right,True,event=event,required=3)
    assert not short.any()
    snap = snaps[n] | {"rows":n}
    assert snap["band"] == dict(counts={0:[5960,0,32,32]},first={0:True})
    assert snap["streaks"] == {0:2}
    copy = deepcopy(snap)
    rows,_,short = C.replay([0,0],[.2,.2],[.01,.01],.1,[True]*2,True,
                            snapshot=snap,order=range(2),required=3)
    assert rows["route"].tolist() == [-1,0] and short.tolist() == [True,False]
    assert snap == copy


@pytest.mark.parametrize("frozen,other",[(.01,.0),(.2,.2),(.2,.3)])
def test_stale_support_resets(frozen,other):
    rows,_,short = C.replay([0]*4,[frozen,.2,.2,.2],[other,.01,.01,.01],.1,[True]*4,True,
                            snapshot=saved(2,True),order=range(4),required=3)
    assert rows["streak"].tolist() == [0,1,2,0]
    assert short.tolist() == [False,False,False,True]


def test_credit_and_frame_costs_count_recovery_once():
    n = 6024
    kinds = np.full(n,"R")
    kinds[6002:] = "N"
    path = np.where(kinds == "R",-1,0)
    path[6002:6005] = path[6012:6016] = -1
    hits = np.where(path == -1,0,16)
    hits[:6002] = 16
    hits[6023] = 15
    timeline = dict(route=path[None],after=np.roll(path,-1)[None],hits=hits[None],
                    duration=np.full(n,32))
    timeline["after"][0,-1] = 0
    got = C.measure(timeline,"Four",kinds,[(6009,6012)])
    assert got == dict(errors=113,false_switches=1,wrong_routes=7,change_windows=3,
                       change_frames=96,burst_windows=4,burst_frames=128,burst_errors=64,
                       recovery_windows=4,recovery_frames=128,recovery_errors=64)


@pytest.mark.parametrize("gain,repeat",[(0,False),(1,True),(16,True),(17,False)])
def test_savings_sign_and_repeat_boundary(gain,repeat):
    def row(errors,false):
        return dict(errors=errors,false_switches=false)

    old = dict(Four=row(700,0),Aligned=row(900,7),Shuffled=row(2000,8))
    new = dict(Four=row(700,0),Aligned=row(700-gain,1),Shuffled=row(1100,3))
    comp = C.differences(old,new)
    arms = {a:dict(late=dict(rn=cost,changes=dict(frames=[100 if a == "Aligned" else 150])))
            for a,cost in new.items()}
    verdict = dict(faster=True,fewer_false=True,fewer_errors=True,useful=True,beats_four=gain>0,
                   prefer_three=True,repeat=repeat,adoption_candidate=gain>0)
    s = dict(comparison=comp,arms=arms,decision=verdict)
    C.decision(s,comp)
    verdict["repeat"] = not repeat
    with pytest.raises(ValueError):
        C.decision(s,comp)
