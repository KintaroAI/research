"""Task 00314. Score marks once per recording and show only prior slot history."""
from types import SimpleNamespace

import numpy as np
import pytest

import familiarity_media as M


def test_mark_comparisons_use_summed_float32_errors():
    loss = np.array([[[.0625,.0625],[.125,0]],[[.125,.025],[.2,0]],[[.125,.1],[.2,0]]],np.float32)
    scores = M.errors(loss)
    assert scores.dtype==np.float32
    np.testing.assert_array_equal(M.marks(scores),[[1,0],[0,1],[1,1]])
    with pytest.raises(ValueError):
        M.errors(loss.astype(np.float64))


def test_counts_pool_both_d_visits_once_per_phase():
    probes = {w:np.zeros((5,2,2),np.float32) for w in M.WORLDS}
    data = probes["features"] = np.zeros((2,1632,2,2),np.float32)
    data[0,1152:,0,0] = 1
    data[1,:192,0,0] = 1
    rows = {(s,w):v for s,w,v in M.grouped(probes)}
    assert len(rows)==9
    for start,expected in zip(M.SLICES,(480,192,0)):
        v = rows[start,"D"]
        assert len(v)==(5 if start=="Open" else 672)
        assert v[:,0].sum()==expected
        assert not rows[start,"A"].any() and not rows[start,"Discs"].any()


def test_no_future_or_current_mark_in_prior_slot_counts():
    path = np.array([0,0,1,1,2])
    seen,marks = M.slots(path,np.array([False,True,False,False,True]))
    np.testing.assert_array_equal(seen,[2,2,0])
    np.testing.assert_array_equal(marks,[1,0,0])
    assert M.slots(path,None)[1] is None


def test_first_relative_miss_is_selected_only_from_d():
    bounds = np.array([480,672,1152,1632])
    flags = np.ones((1632,2),bool)
    flags[[7,1000],0] = False
    plain = M.stops(bounds,flags)
    assert [t for t,focus in plain]==[0,479,480,671,672,1151,1152,1631]
    assert not any(focus for t,focus in plain)
    flags[[1466,1467],0] = False
    assert [(t,f) for t,f in M.stops(bounds,flags) if f]==[(1466,True)]
    flags[480,0] = False
    assert len(M.stops(bounds,flags))==8


def test_video_visits_all_views_in_order(monkeypatch):
    monkeypatch.setattr(M,"frequency",lambda groups:"opening")
    monkeypatch.setattr(M,"summary",lambda report:"closing")
    monkeypatch.setattr(M,"live",lambda view:view.t)
    views = [SimpleNamespace(t=t,focus=t==7) for t in range(9)]
    scenes = list(M.scenes(None,None,views))
    assert [label for label,n in scenes]==["opening",*range(9),"closing"]
    assert sum(n for label,n in scenes)<55*M.FPS
