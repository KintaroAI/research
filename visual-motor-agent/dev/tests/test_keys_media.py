"""Task 00304. Source the displayed cases from routing decisions alone."""
import numpy as np
import pytest

import keys_media as M


def test_first_change_is_the_first_disagreement():
    teacher = np.array([2,1,0,0])
    assert M.first_change(teacher,np.array([2,1,2,1]))==2
    with pytest.raises(ValueError,match="No disagreement"):
        M.first_change(teacher,teacher)


@pytest.mark.parametrize("world",["A","D"])
def test_display_identifies_route_and_score_on_exact_board(world):
    i = 129
    teacher = np.zeros(i+1,np.uint8)
    paths = np.zeros((3,3,i+1),np.uint8)
    paths[:,:,i] = [[1,0,2],[2,0,1],[0,1,2]]
    pages = M.cross_data.exam(world)
    frame = lambda k,j: M.cross_data.render(pages[k][1,1,j])
    truth = frame("future",6)
    candidates = np.zeros((3,i+1,64,64),np.uint8)
    candidates[2,i] = truth
    sample = M.example(world,i,teacher,paths,candidates)
    np.testing.assert_array_equal(sample.now,frame("history",-1))
    np.testing.assert_array_equal(sample.truth,truth)
    np.testing.assert_array_equal(sample.selected,[[0,1,0,2],[0,2,0,1],[0,0,1,2]])
    np.testing.assert_array_equal(sample.frames[sample.selected[0,-1]],truth)
    assert sample.values==["0/16","0/16","16/16"]


def test_motion_uses_requested_recording_and_eighth_step(monkeypatch):
    from types import SimpleNamespace
    i = 257
    frames = np.zeros((1,40,64,64),np.uint8)
    frames[0,:,0,0] = np.arange(40)
    def recording(seed):
        assert seed==M.cross_discs.OPEN[1]
        return SimpleNamespace(frames=frames),np.array([0,0]),np.array([23,29])
    def read(rows,images):
        np.testing.assert_array_equal(rows,[i,i,i])
        np.testing.assert_array_equal(images[:,0,0],[3,4,5])
        return {"food":{"hits":[0,1,2],"n":[2,2,2]}}
    monkeypatch.setattr(M.cross_discs,"_recording",recording)
    monkeypatch.setattr(M.cross_discs,"read",read)
    candidates = np.zeros((3,i+1,64,64),np.uint8)
    candidates[:,i,0,0] = [3,4,5]
    sample = M.example("Discs",i,np.ones(i+1,np.uint8),np.zeros((3,3,i+1),np.uint8),candidates)
    assert sample.now[0,0]==29 and sample.truth[0,0]==37
    assert sample.values==["0/2","1/2","2/2"]
