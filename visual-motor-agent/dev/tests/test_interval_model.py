import numpy as np
import pytest

import interval_model as model
from interval_scores import decision, results
from shift_check import IDS


def histories(widths,age):
    a,b,c = widths
    return np.repeat(np.array([1,2,3,4],np.uint8),[24-b-c-age-1,b,c,age+1])[None,:,None,None].repeat(
        64,2).repeat(64,3)


def test_detection():
    # Two changes can give exactly one complete interval, even at the oldest edge.
    x = histories((2,10,10),3)
    observed,timing = model.observe(x)
    assert observed[0,:,0,0].tolist()==[2,2,3,4]
    assert timing["missing"][:,0].tolist()==[False,False,True]
    assert timing["period"][:,0].tolist()==[0,0,10]
    assert timing["jumps"][2,0].tolist()==[0]*6+[1,1]
    assert (timing["jumps"][:2]==-1).all()


def test_disagree():
    x = histories((2,5,7),1)
    observed,timing = model.observe(x)
    assert observed[0,:,0,0].tolist()==[1,2,3,4]
    assert timing["period"][:,0].tolist()==[0,0,7]
    assert not timing["missing"].any()


def test_overdue():
    x = histories((3,4,4),9)
    _,timing = model.observe(x)
    assert timing["period"][:,0].tolist()==[0,4,4]
    assert timing["jumps"][1:,0].tolist()==[[1]*4+[2]*4]*2


@pytest.mark.parametrize("x",[histories((3,2,3),1),np.zeros((1,24,64,64),np.uint8)])
def test_fallback(x):
    _,timing = model.observe(x)
    assert not timing["period"].any()
    assert (timing["jumps"]==-1).all()


def test_times_and_board():
    f = model.draws("Four")
    t = model.positions(f["intervals"],f["age"])
    np.testing.assert_array_equal(t,(np.arange(-23,9)+f["age"][:,None])//4)
    for w in ("A","D"):
        boards = f["starts"][f["board"]]
        y = model.pages(w,boards,t)
        np.testing.assert_array_equal(y[:,23],boards)
        f[w+"_guesses"] = np.stack([IDS[y[:,24:]]]*3)
        f[w+"_route"] = np.full((3,len(t)),int(w=="D"),np.uint8)
        f[w+"_period"] = np.full((3,len(t)),4,np.uint8)
        f[w+"_missing"] = np.zeros((3,len(t)),bool)
        f[w+"_jumps"] = np.stack([t[:,24:]]*3)
    f["D_guesses"][2,0,6] = 65
    f["A_jumps"][2,0,6] = 0
    f["D_jumps"][2,0,6] = 0
    row = results(f)["One"]
    assert row["wrong_timing"]==1 and row["misses_wrong_timing"]==16
    assert row["misses_right_timing"]==0 and row["misses_fallback"]==0
    assert row["joint"]["correct"]<row["joint"]["total"]


def test_thresholds():
    rows = {k:{p:dict(joint=dict(correct=95,total=100),mean=90)
               for p in model.NAMES} for k in model.WORLDS}
    assert not decision(rows)["regular"]
    rows["Ten"]["One"]["mean"] = 95
    rows["Alternating"]["One"]["mean"] = 88
    assert decision(rows)==dict(regular=True,general=True)
    rows["Alternating"]["One"]["mean"] = 87
    assert decision(rows)==dict(regular=True,general=False)
    rows["Four"]["Two"]["joint"]["correct"] = 97
    assert not decision(rows)["regular"]
