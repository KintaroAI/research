"""Task 00332. Check the frame seam, return scoring and selected examples."""
from types import SimpleNamespace

import numpy as np
import pytest

import absence_media as M


def test_gap_tick_one_includes_the_last_31_discs_frames():
    labels = np.repeat([M.A,M.DISCS],40)
    chosen = np.ones(80,dtype=np.uint8)
    steady = chosen.copy()
    steady[:31] = 3
    frames,mixed,counts,running = M.inventory(labels,np.stack([chosen,chosen,steady]))
    np.testing.assert_array_equal(frames[:32],[M.DISCS]*31+[M.A])
    np.testing.assert_array_equal(np.flatnonzero(mixed),np.r_[0:31,40:71])
    np.testing.assert_array_equal(counts[:,:,1],[[9,9,62],[9,9,62],[9,9,31]])
    np.testing.assert_array_equal(counts[2,:,3],[0,0,31])
    np.testing.assert_array_equal(running[:,[0,1,31,32,80]],[[0,1,31,32,80],[0,1,31,32,80],[0,0,0,1,49]])
    steady[4] = 2
    with pytest.raises(ValueError):
        M.inventory(labels,np.stack([chosen,chosen,steady]))


def test_retention_requires_both_d_readouts_and_all_floors():
    def row(key,fixed,joint=60.,food=45.):
        return dict(Key=dict(pct=dict(D=key,joint=joint,Discs=food)),Second=dict(pct=dict(D=fixed)))
    start = row(88.,89.)
    assert M.retained(row(86.,87.),start)
    assert not M.retained(row(85.99,89.),start)
    assert not M.retained(row(88.,86.99),start)
    assert not M.retained(row(88.,89.,59.9),start)
    assert not M.retained(row(88.,89.,food=44.9),start)
    assert not M.retained(row(79.,89.),row(80.,89.))


def test_later_frames_pool_glyphs_and_exclude_age_zero():
    ages = {str(i):dict(all=dict(D=i+1,total=10)) for i in range(7)}
    assert M.by_age(dict(pairs=dict(ages=ages)))==(10.,45.)


def test_video_covers_opening_seam_slot_two_and_all_return_horizons(monkeypatch):
    paths = np.zeros((3,240000),dtype=np.uint8)
    assert M.excerpts(paths)[-1]+59==240000
    paths[0,3900] = 1
    monkeypatch.setattr(M,"forecasts",lambda d,t,h=7:("prediction",t,h))
    monkeypatch.setattr(M,"event",lambda d,t:("event",t))
    monkeypatch.setattr(M,"trajectory",lambda d:"accuracy")
    monkeypatch.setattr(M,"exposure",lambda d:"counts")
    pages,holds = zip(*M.scenes(SimpleNamespace(paths=paths)))
    assert ("event",1) in pages and ("event",2501) in pages and ("event",3901) in pages
    assert ("prediction",0,7) in pages
    assert all(("prediction",240000,i) in pages for i in range(1,9))
    assert sum(holds)<=55*M.FPS
