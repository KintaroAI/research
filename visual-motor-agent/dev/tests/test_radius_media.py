"""Task 00313. Check registration of selected examples, costs and summary."""
from types import SimpleNamespace

import numpy as np
import pytest

import radius_media as M


def test_selection_skips_mixed_disagreement_and_returns_end_of_history():
    labels = np.repeat([0,2],40)
    choices = np.zeros((4,len(labels)-31),np.uint8)
    choices[1,9:40] = 2
    assert M.first_difference(labels,choices) is None
    choices[0,40:] = 2
    assert M.first_difference(labels,choices)==63
    assert M.first_difference(labels,choices[[1,0,2,3]])==63


def test_motion_insertion_preserves_exact_return_frame():
    letters = np.arange(80)
    labels = np.repeat([2,0],40)
    tape = np.arange(500)+80
    images,source = M.insert(letters,labels,40,tape)
    np.testing.assert_array_equal(images[39:541],np.r_[39,tape,40])
    np.testing.assert_array_equal(source,np.repeat([2,1,0],[40,500,40]))
    with pytest.raises(ValueError):
        M.insert(letters,labels,40,tape[1:])


def test_margin_explains_why_guard_and_nearest_differ():
    scores = np.array([[.9,.2,.8],[.87,.2,.9]])
    demo = SimpleNamespace(scores=scores,radii=np.full(3,.13),frames=np.arange(33),labels=np.zeros(33),
                           choices=np.array([[0,0],[0,0],[0,0],[0,2]]))
    row,values,best,previous = M.explain(demo,24)
    np.testing.assert_array_equal(best,2)
    np.testing.assert_array_equal(previous,0)
    np.testing.assert_array_equal(row.choices,[0,0,0,2])
    np.testing.assert_allclose(values[1]-values[0],.13*np.log(.13))
    np.testing.assert_allclose(values[2],values[0])
    demo.choices[0,1] = 2
    with pytest.raises(AssertionError):
        M.explain(demo,24)


def test_fresh_rule_requires_pooled_reduction_and_both_group_passes():
    rows = {g:dict(Guard=dict(errors=0),Radius=dict(errors=0,passed=True)) for g in M.GROUPS}
    rows["Develop"]["Guard"]["errors"] = 999
    assert M.decision(rows)==(0,0,False)
    rows["Rapid"]["Guard"]["errors"] = 2
    rows["Three"]["Radius"]["errors"] = 1
    assert M.decision(rows)==(2,1,True)
    rows["Three"]["Radius"]["passed"] = False
    assert M.decision(rows)==(2,1,False)


def test_metrics_keep_rare_hits_and_absent_sources_distinct():
    row = dict(pure=[[1,0,30000],[0,0,0],[0,0,60]],mixed=[[0,0,4],[0,0,0],[2,0,1]],
               changes=6,errors=30000,longest=7,within31=11,switches=12)
    assert M.metrics(row)==["30,000","100.00%","<0.01%","—","7","6","6","11/12"]


def test_movie_covers_both_cuts_without_skipping_frames(monkeypatch):
    monkeypatch.setattr(M,"motion",lambda cut,back,d:(back,d))
    monkeypatch.setattr(M,"disagreement",lambda demo,frame:None)
    monkeypatch.setattr(M,"results",lambda rows:None)
    scenes = list(M.scenes(None,None,None,None))
    assert [s for s,n in scenes if s is not None]==[(b,d) for b in (False,True) for d in range(-8,36)]
    assert sum(n for s,n in scenes)<55*M.FPS
