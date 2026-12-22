"""Check pulse timing, rotation, abandoned decisions and paired excerpts."""
from types import SimpleNamespace

import numpy as np
import pytest

import entry_media as M


def test_abandoned_excludes_requests_confirmed_on_the_next_tick():
    request = np.array([1,1,1,1,0,1,1,0,1],bool)
    held = np.array([0,1,1,0,0,1,1,0,1],bool)
    np.testing.assert_array_equal(M.abandoned(held,request),[0,0,0,0,0,1,1,0,1])


def test_rotated_and_interrupted_frames_are_one_based_and_leave_the_archive_intact():
    raw = np.arange(100)
    rotated = SimpleNamespace(start=30,frames=raw,patch=None)
    pulse = SimpleNamespace(start=0,frames=raw,patch=np.arange(10)+100)
    assert [M.frame(rotated,t) for t in (1,70,71,100)]==[30,99,0,29]
    assert [M.frame(pulse,t) for t in (1,10,11,100)]==[100,109,10,99]
    assert raw[0]==0


def test_exact_pulse_is_seven_ticks_and_keeps_a_afterwards():
    labels = np.repeat([2,0,2],[141,7,440])
    assert M.pulse_range(labels)==(142,149)
    labels[148] = 0
    with pytest.raises(ValueError):
        M.pulse_range(labels)


def test_movie_covers_every_first_arrival_and_pulse_transition():
    labels = np.repeat([2,0,2,1,0,2],[554,56,1890,500,547,700])
    orders = [SimpleNamespace(labels=np.roll(labels,-s)) for s in M.STARTS]
    orders[3].labels[141:148] = 0
    parts = list(M.excerpts(orders))
    assert len(parts)==9
    for i,first in enumerate((555,548,501)):
        assert first in parts[2*i][2]
    assert 1048 in parts[5][2]
    assert set(range(142,150))<=set(parts[6][2])
    assert 555 in parts[7][2] and 2501 in parts[8][2]
    assert sum(len(ticks) for _,_,ticks in parts)+24*M.FPS<=55*M.FPS


def test_ordered_transfer_and_stress_results_remain_separate():
    transfer = dict(Provisional=True,Wait24=True,One=False)
    stress = dict(Provisional=False,Wait24=False,One=False)
    assert M.winners(transfer)=="Wait 24, Provisional"
    assert M.winners(stress)=="None"
