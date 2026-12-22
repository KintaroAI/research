from types import SimpleNamespace

import numpy as np
import pytest

import repack_media as M


def test_index_three_changes_meaning_exactly_at_recruitment():
    assert M.display(3,3)==4
    assert M.display(3,4)==3
    assert M.display(4,4)==4
    assert M.display(1,3)==M.display(1,4)==1
    with pytest.raises(ValueError):
        M.display(4,3)


def test_charged_float32_arrays_include_both_moments_and_every_key():
    assert M.budget(3)==(47424,94848,16384,158656)
    assert M.budget(4)==(63232,63232,20480,146944)
    assert 4*(M.budget(3)[-1]-M.budget(4)[-1])==46848


def test_split_requires_idle_writer_and_inherits_skip_sentinel():
    keys,writes = np.full(140,4,np.uint8),np.full(140,3,np.uint8)
    keys[:43],writes[:43] = 255,4
    keys[:12],writes[:12] = 1,0
    prefix = np.full(100,3,np.uint8)
    split = np.arange(140)==43
    r = M.trace(keys,writes,prefix,split,1)
    assert r.when==44 and (r.status[:12]==M.B.LOST).all()
    assert (r.status[43:]==M.B.KEPT).sum()==64
    keys[12],writes[12] = 1,0
    with pytest.raises(ValueError):
        M.trace(keys,writes,prefix,split,1)


@pytest.mark.parametrize("ticks",[M.C.SHORT,M.C.SAVES])
def test_show_first_allocation_and_both_clocks(monkeypatch,ticks):
    d = SimpleNamespace(ticks=ticks,trace=SimpleNamespace(when=44))
    monkeypatch.setattr(M,"board",lambda d,t,age=3:(t,age))
    monkeypatch.setattr(M,"event",lambda d,t:t)
    monkeypatch.setattr(M,"report",lambda d:"report")
    monkeypatch.setattr(M,"storage",lambda d:"storage")
    monkeypatch.setattr(M.N,"trajectory",lambda d:"trajectory")
    frames,holds = zip(*M.scenes(d))
    assert holds[frames.index(44)]==M.FPS
    assert (ticks[-1],0) in frames and (ticks[-1],3) in frames
    assert "trajectory" in frames and "storage" in frames
    assert sum(holds)<55*M.FPS
