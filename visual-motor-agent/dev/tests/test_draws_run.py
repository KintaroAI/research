"""Task 00291. Paired draws, causal replay, all-path credit and independent costs."""
import numpy as np
import pytest

import band_data
from draws_check import bits, mistakes
from draws_inputs import credit
from draws_run import follow, joint, schedule
from draws_stats import evaluate, paired


@pytest.mark.parametrize("test",[False,True])
def test_sampling(test):
    seed = 11
    p = band_data.strips(test,seed=seed)
    directions = p[:,:,:,32:].mean((2,3)) > p[:,:,:,:32].mean((2,3))
    right,shuffled = bits(band_data.kinds(test),test,seed)
    np.testing.assert_array_equal(directions,[right,right,shuffled])
    assert np.array_equal(p[0],p[1])
    assert not np.array_equal(p[0],p[2])
    assert not np.array_equal(p[0],band_data.strips(test,seed=12)[0])


def test_credit_requires_equal_outcomes_even_for_the_unselected_path():
    a = np.array([0])
    credit(a,[1.],[.5],.6,a)
    with pytest.raises(ValueError,match="Path-dependent"):
        credit(a,[.5],[.5],.6,a)
    with pytest.raises(ValueError,match="Invalid evidence"):
        credit(a,[np.nan],[.5],.6,a)


def test_replay_commits_before_feedback_and_restarts():
    strips = np.zeros((5,2,64),np.uint8)
    strips[:,:,32:] = 50
    data = dict(order=[3,1,4,0,2],match=[0]*5,frozen=[1]*5,spare=[0]*5,threshold=.5)
    saved = dict(active={0:-1},streaks={0:0},band=dict(counts={0:[32,0,32,32]},first={0:False}))
    for wins in (3,2):
        route,after,end = follow(data,strips,True,wins,saved=saved)
        assert list(route[data["order"]]) == [-1]*wins+[0]*(5-wins)
        assert after[data["order"][wins-1]] == 0 and end["active"][0] == 0
        assert saved["active"][0] == -1 and saved["streaks"][0] == 0
    data.update(event=[-1]*5,learnslot=[0]*5,order=range(5))
    data["event"][0] = 0
    data["match"][0] = -1
    data["learnslot"][2] = -1
    with pytest.raises(ValueError,match="credit changed at 2"):
        follow(data,strips,True,3)


def test_timing_ignores_unrelated_openings_and_includes_first_test_change():
    ids,expected,changes = schedule(False)
    assert len(ids) == 32508 and len(changes) == 11 and expected[0] == -1
    assert ids[changes[0]] == 9486
    ids,expected,changes = schedule(True)
    assert len(changes) == 48 and changes[0] == 0
    assert ids[changes[1]] == 4864 and expected[changes[1]] == 0


def test_joint_needs_all_six_answers_at_each_cell():
    hits = np.ones((3*1536,16),bool)
    hits[0,1] = hits[1,1] = hits[-1536,1] = False
    assert joint(hits)["joint"] == 100*12287/12288
    hits[-1,2] = False
    assert joint(hits)["gap64"] == 100*2047/2048
    assert joint(hits)["gap48"] == 100


@pytest.mark.parametrize("wins,false,extra",[(2,1,[12,13,14]),(3,1,[13,14,15]),(4,0,[])])
def test_false_switch_and_recovery(wins,false,extra):
    cues = np.ones(25,bool)
    cues[10:13] = False
    wrong,n = mistakes(cues,np.array([0]),np.array([10]),np.array([13]),wins)
    assert n == false
    assert np.flatnonzero(wrong).tolist() == list(range(wins))+extra


def test_reliable_mean_alone_does_not_change_default():
    result = paired(np.array([1]*70+[0]*20+[-1]*10))
    assert result["wins"] == 70 and result["ties"] == 20 and result["losses"] == 10
    assert result["lower"] > 0
    x = dict(vs_four=result,frames_saved=result,errors=dict(mean=50),false=dict(mean=1))
    other = dict(errors=dict(mean=80),false=dict(mean=2))
    table = dict(Three=x,Two=other,Shuffled=other)
    assert not evaluate(table,100)["frequent_win"]
    result.update(wins=75,ties=15)
    assert all(evaluate(table,100).values())
