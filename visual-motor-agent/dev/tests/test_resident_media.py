from types import SimpleNamespace

import numpy as np
import pytest

import resident_media as M


def series():
    writes = np.full(256,4,np.uint8)
    writes[31:94] = 2
    writes[100:174] = 2
    writes[180:] = 1
    cold = np.zeros(256,bool)
    cold[[31,100,180]] = True
    evicted = np.full(256,4,np.uint8)
    evicted[163] = 1
    evicted[243] = 3
    residents = np.repeat(np.array([[1,3]],np.uint8),256,axis=0)
    residents[163:243] = (3,2)
    residents[243:] = (2,1)
    return writes,np.full(64,4,np.uint8),cold,evicted,residents,np.full(256,3,np.uint8)


def test_first_retained_block_delays_eviction_and_63_steps_are_discarded():
    r = M.record(*series())
    assert (r.status[31:94]==M.B.LOST).all()
    assert (r.status[100:132]==M.B.KEPT).all()
    assert not (r.wrong[:180]).any() and r.wrong[180:].all()
    assert r.mixed.sum()==31
    assert r.cold.sum()==3 and (r.evicted<4).sum()==2


def test_no_eviction_on_activation():
    rows = series()
    rows[3][31] = 1
    with pytest.raises(AssertionError):
        M.record(*rows)


def test_opening_streak_keeps_only_the_source_updates_confirmed():
    writes = np.full(800,4,np.uint8)
    writes[:11] = 3
    prefix = np.full(55,3,np.uint8)
    residents = np.repeat(np.array([[1,3]],np.uint8),800,axis=0)
    r = M.record(writes,prefix,np.zeros(800,bool),np.full(800,4,np.uint8),residents,np.zeros(800,np.uint8))
    assert (r.status[:11]==M.B.LOST).all()
    assert not r.cold.any() and not (r.status==M.B.KEPT).any()


def test_joint_floors_include_paddle_and_df():
    p = dict(joint=60,DF=60,D=80,E=80,Discs=45)
    row = dict(pct=p,paddle=dict(hits=70,n=100))
    assert M.meets(row)
    p["DF"] = 59.99
    assert not M.meets(row)
    p["DF"] = 60
    row["paddle"]["hits"] = 69
    assert not M.meets(row)


def test_movie_stops_on_the_first_replacement_for_each_specialist(monkeypatch):
    size = 48000
    cold = np.zeros(size,bool)
    evicted = np.full(size,4,np.uint8)
    writes = np.full(size,4,np.uint8)
    times = [830,1630,2430,3230]
    for j,i in enumerate(times):
        cold[i] = True
        writes[i:i+70] = j
        evicted[i+63] = (j+1)%4
    r = SimpleNamespace(cold=cold,writes=writes,evicted=evicted,status=np.zeros(size,int))
    d = SimpleNamespace(ticks=M.C.SAVES,labels=np.zeros(size),runs=(None,r))
    monkeypatch.setattr(M,"event",lambda d,i:i)
    for name in ("forecast","access","trend","accuracy"):
        monkeypatch.setattr(M,name,lambda *a:None)
    pages,holds = zip(*M.scenes(d))
    for i in times:
        assert i in pages and i+63 in pages
    assert sum(holds)<55*M.FPS
