"""Task 00352. Verify attribution, distinct reader controls and timing."""
from types import SimpleNamespace

import numpy as np
import pytest

import relative_media as M


def test_admission_and_simultaneous_writing_are_distinct():
    keys = np.array([255,1,1,2])
    writes = np.array([3,3,0,1])
    admitted = np.array([False,True,True,False])
    assert M.admissions(keys,writes,admitted)==(2,1)
    with pytest.raises(ValueError):
        M.admissions(keys,writes,~admitted)
    with pytest.raises(ValueError):
        M.admissions(keys,writes,admitted.astype(np.uint8))


def test_original_reader_uses_original_choice_on_new_checkpoint_and_only_after_release(tmp_path,monkeypatch):
    folder = tmp_path/"Cede"
    folder.mkdir()
    old = np.array([[0],[3]],np.uint8)
    new = np.array([[0],[1]],np.uint8)
    np.savez(folder/"selection.npz",rescued=np.zeros(2,bool),original_Breakout_route=old,Breakout_route=new)
    for t in (0,1):
        np.savez(folder/f"{t}.npz",values=np.arange(3)[:,None])
    run = SimpleNamespace(name="Cede",when=1,keys=np.array([255,1]),writes=np.array([3,0]),
                          scores={t:{"Key":int(new[t,0]),"Copy":None} for t in (0,1)})
    monkeypatch.setattr(M.C,"WORLDS",("Breakout",))
    monkeypatch.setattr(M,"fingerprint",lambda v:str(v[0]))
    (tmp_path/"forecasts").mkdir()
    for i in range(4):
        np.savez(tmp_path/"forecasts"/f"{i}.npz",id=i)
    monkeypatch.setattr(M,"targets",lambda:None)
    monkeypatch.setattr(M.cross_discs,"cases",lambda:None)
    monkeypatch.setattr(M.E,"unpack",lambda f:int(f["id"]))
    seen = []
    def table(slots,key,truth,copy):
        seen.append(slots)
        return {"Key":slots[key["Breakout"][0]]}
    monkeypatch.setattr(M.E,"table",table)
    M.rescore(tmp_path,SimpleNamespace(ticks=[0,1],runs=[run]),np.array([3]))
    assert seen==[[0,1,2]]*2+[[0,1,2,3]]*2
    assert run.original=={0:0,1:3}


@pytest.mark.parametrize("ticks",[M.C.SHORT,M.C.SAVES])
def test_examples_include_exception_and_stay_within_previous_screen(monkeypatch,ticks):
    run = SimpleNamespace(when=300,rescued=np.arange(ticks[-1])==800)
    data = SimpleNamespace(ticks=ticks,runs=[None,run])
    monkeypatch.setattr(M,"event",lambda d,t:t)
    monkeypatch.setattr(M.C,"forecast",lambda d,t,h=8:(t,h))
    monkeypatch.setattr(M.C,"comparison",lambda d:"comparison")
    for name in ("impact","trajectory","safety"):
        monkeypatch.setattr(M,name,lambda d,s=name:s)
    frames,holds = zip(*M.scenes(data))
    assert 300 in frames and 801 in frames and max(M.moments(run))<=6000
    assert "safety" in frames and (ticks[-1],8) in frames
    assert sum(holds)<=55*M.FPS
