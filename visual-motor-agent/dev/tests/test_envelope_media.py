"""Task 00315. Check source registration, threshold comparisons and first uses."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

import envelope_media as M


LIMITS = dict(Quantile=.025,Absolute=.125,Maximum=.035)


def test_method_order_and_strict_threshold():
    cost = np.array([.025,.035,.125,.126],np.float32)
    np.testing.assert_array_equal(M.marks(cost,LIMITS),[[0,0,0],[0,1,0],[1,1,0],[1,1,1]])


def test_count_original_cost_once_per_history_even_with_two_d_visits():
    prior = {w:np.zeros((5,2,2),np.float32) for w in M.WORLDS}
    prior["features"] = np.zeros((2,1632,2,2),np.float32)
    loss = np.zeros((1632,2,2),np.float32)
    loss[:,0,:] = [.012,.013]
    loss[:,1,:] = 1
    loss[1152:,0,0] = .12
    grouped = M.group(loss,prior)
    np.testing.assert_array_equal(M.histogram(grouped).sum(1),[480,672,480])
    np.testing.assert_array_equal(M.marks(grouped["D"][2],LIMITS).sum(0),[480,480,480])
    grouped["Discs"][2][0] = 1
    with pytest.raises(ValueError,match="outside"):
        M.histogram(grouped)


def test_start_frame_breakdown_selects_only_new_a():
    offset = np.zeros(1632,np.uint8)
    offset[672:728] = 2
    loss = np.zeros((1632,2,2),np.float32)
    loss[672:728,0,1] = .036
    loss[:672] = 1
    result = M.by_start(offset,loss,LIMITS)
    np.testing.assert_array_equal(result[2],[56,56])
    np.testing.assert_array_equal(result.sum(0),[56,480])


def test_selected_frames_respect_start_and_camera_trimming():
    def digest(frames):
        return np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    motion = np.arange(48).reshape(2,24)
    observed,_ = M.history(193,5,motion,digest(motion[1]))
    np.testing.assert_array_equal(observed,motion[1])
    expected = M.cross_data.render(M.cross_data.episode("D",15192)[6:30])
    observed,_ = M.history(1152,6,None,digest(expected))
    np.testing.assert_array_equal(observed,expected)
    with pytest.raises(AssertionError):
        M.history(1152,5,None,digest(expected))


def test_mark_only_new_slots_opened_during_a_and_play_visit_endpoints(monkeypatch):
    bounds = np.array([480,672,1152,1632])
    maximum = np.zeros(1632,int)
    maximum[[1,2]] = 1
    maximum[8:] = 2
    stops = M.stops(bounds,maximum)
    assert [(t,j) for t,j in stops if j]==[(0,1),(1,2),(8,3)]
    assert [t for t,j in stops]==[0,1,8,479,480,671,672,1151,1152,1631]
    views = [SimpleNamespace(t=t,focus=j) for t,j in stops]
    monkeypatch.setattr(M,"live",lambda v,limits:v.t)
    monkeypatch.setattr(M,"distribution",lambda *args:"distribution")
    monkeypatch.setattr(M,"summary",lambda report:"summary")
    scenes = list(M.scenes(None,None,None,views,None))
    assert sum(n for page,n in scenes)<55*M.FPS
    assert [p for p,n in scenes[1:-1]]==[t for t,j in stops]


def test_perfect_assignment_is_independent_of_open_pass():
    phase = [[dict(correct=1632,passed=False)] for j in range(6)]
    fresh = [[dict(correct=1632-(j%2),passed=True)] for j in range(6)]
    assert M.totals(dict(results=[phase,phase,fresh]),0)==([0,0,6],3)
