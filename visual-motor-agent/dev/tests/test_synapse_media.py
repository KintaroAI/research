"""Task 00337. Paired units, mask accounting and the two possible endpoints."""
from types import SimpleNamespace

import numpy as np
import pytest

import synapse_media as M


def test_baseline_scales_paired_fractions_but_keeps_raw_replacements():
    old = dict(Key=dict(pct=dict(D=50,joint=12.3),D=dict(correct=M.CELLS//2),choice=dict(D=[0,896,0])))
    extra = dict(Key=dict(E=M.CELLS//4,D=M.CELLS//2,both=M.CELLS//8,choice=[896,0,0],replacement=791))
    key = M.control(old,extra)["Key"]
    assert key["pct"]==dict(D=50,joint=12.3,E=25,DE=12.5)
    assert key["choice"]==dict(D=[0,896,0],E=[896,0,0])
    assert key["replacement"]==791
    extra["Key"]["D"] -= 1
    with pytest.raises(ValueError):
        M.control(old,extra)


def test_all_four_floors_are_inclusive_and_de_is_only_diagnostic():
    assert M.passes(dict(M.FLOORS,DE=0))
    for k,v in M.FLOORS.items():
        assert not M.passes({**M.FLOORS,k:v-.001,"DE":100})


def test_unchanged_plastic_and_changed_frozen_weights_are_distinguished():
    mask = np.array([True,False,True,False])
    opening = np.zeros(4)
    sizes = np.array([2,2])
    _,changed = M.mask_summary(mask,sizes,opening,np.array([0,0,0,1]))
    assert changed==1
    with pytest.raises(ValueError):
        M.mask_summary(mask,sizes,opening,np.array([1,0,0,1]))
    with pytest.raises(ValueError):
        M.mask_summary(mask,sizes+1,opening,opening)


def test_different_endpoints_cannot_look_like_early_stop(tmp_path):
    for arm in M.DEFAULT:
        root = tmp_path/arm
        root.mkdir()
        np.savez(root/"training.npz",chosen=np.zeros(6000))
    assert M.schedule(tmp_path,M.DEFAULT,None)==(0,500,3000,6000)
    np.savez(root/"training.npz",chosen=np.zeros(48000))
    with pytest.raises(ValueError):
        M.schedule(tmp_path,M.DEFAULT,None)
    with pytest.raises(ValueError):
        M.schedule(tmp_path,M.DEFAULT,(0,500,6000))


@pytest.mark.parametrize("ticks",[M.I.SAVES[:4],M.I.SAVES])
def test_film_shows_each_checkpoint_and_second_age_for_both_runs(ticks,monkeypatch):
    monkeypatch.setattr(M,"forecast",lambda d,t,age=3:(t,age))
    monkeypatch.setattr(M,"detail",lambda d:"detail")
    monkeypatch.setattr(M,"trajectory",lambda d:"trajectory")
    frames,holds = zip(*M.scenes(SimpleNamespace(ticks=ticks)))
    assert all((t,3) in frames for t in ticks)
    assert (ticks[-1],0) in frames
    assert sum(holds)<=55*M.FPS
