"""Task 00311. Register switch delays to the last observed frame."""
from types import SimpleNamespace

import numpy as np
import pytest

import handoff_media as M


@pytest.mark.parametrize("old,new",[(0,2),(2,0)])
def test_mixed_window_counts_are_relative_to_the_decision(old,new):
    labels = np.repeat([old,new],32).astype(np.uint8)
    choices = np.repeat(np.array([[old],[new],[1],[3]],np.uint8),33,axis=1)
    choices[0,1] = new
    raw,relative = M.mixed(labels,choices)
    assert raw[0,-1,new]==relative[0,0,1]==1
    np.testing.assert_array_equal(raw.sum(-1),np.ones((4,31)))
    np.testing.assert_array_equal(relative.sum(1),[[30,1,0,0],[0,31,0,0],[0,0,31,0],[0,0,0,31]])


def test_no_padding_after_the_last_recorded_decision():
    labels = np.repeat([0,2],[40,5])
    choices = np.zeros((4,len(labels)-31),np.uint8)
    raw,relative = M.mixed(labels,choices)
    np.testing.assert_array_equal(raw[:,26:,0],1)
    np.testing.assert_array_equal(relative[:,:5,0],1)
    assert relative.sum()==raw.sum()==4*5


def test_window_keeps_the_next_eight_frames_out_of_the_input():
    sample = SimpleNamespace(frames=np.arange(80),labels=np.repeat([0,2],40),
                             scores=np.arange(49),choices=np.tile(np.arange(49),(4,1)))
    row = M.window(sample,39)
    np.testing.assert_array_equal(row.history,np.arange(16,40))
    np.testing.assert_array_equal(row.labels,np.repeat([0,2],[24,8]))
    assert row.scores==16 and (row.choices==16).all()
    for t in (22,72):
        with pytest.raises(ValueError):
            M.window(sample,t)


def test_first_two_changes_play_without_skipping_frames(monkeypatch):
    monkeypatch.setattr(M,"event",lambda demo,i,d:(i,d))
    monkeypatch.setattr(M,"results",lambda rows:None)
    monkeypatch.setattr(M,"composition",lambda totals:None)
    frames = list(M.scenes(None,None,None))
    assert [f for f,n in frames if f is not None]==[(i,d) for i in range(2) for d in range(-12,36)]
    assert sum(n for f,n in frames)<55*M.FPS
