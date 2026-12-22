"""Check retimed key windows, fixed open lookup and separation of failures."""
from types import SimpleNamespace

import numpy as np
import pytest

import aligned_media as M


def test_aligned_uses_the_first_24_retimed_frames_while_raw_uses_the_original():
    frames = (np.arange(38)//8)[:,None,None]
    raw,aligned = M.writer_views(frames,True)
    np.testing.assert_array_equal(raw[:,0,0],np.repeat([0,1,2],8))
    np.testing.assert_array_equal(aligned[:,0,0],np.repeat([0,1,2,3],[6,7,7,4]))
    with pytest.raises(ValueError):
        M.writer_views(frames,False)


def test_fallback_returns_first_24_without_offset():
    frames = np.arange(38)[:,None,None]
    raw,aligned = M.writer_views(frames,False)
    np.testing.assert_array_equal(raw,frames[:24])
    np.testing.assert_array_equal(raw,aligned)


def test_raw_reference_uses_one_fixed_case_and_maps_each_method_independently():
    slots = np.full((2,29,6,2,896),2,np.uint8)
    mapping = np.broadcast_to([2,0,1],(*slots.shape[:-1],3)).copy()
    slots[0,M.CASE,0,0,7:116] = 0
    mapping[1,0,0,1] = [1,2,0]
    slots[1,0,0,1,7] = 1
    index,choices,matched = M.fixed_case(slots,mapping)
    assert index==7 and choices[0,M.CASE].tolist()==[0,2]
    assert matched[0,M.CASE].tolist()==[1,0]
    assert matched[1,0,1]==0


def test_grid_reports_lookup_failure_even_with_perfect_assignment():
    shape = (2,29,6,2)
    errors = np.zeros((*shape,3),int)
    assigned = np.ones(shape,bool)
    opened = np.broadcast_to(M.SIZES,errors.shape).copy()
    opened[0,M.CASE,5,0,0] = 785
    reads = (100*opened>=95*M.SIZES).all(-1)
    data = SimpleNamespace(errors=errors,opened=opened,assigned=assigned,identified=reads)
    wrong,weakest,writes,ok = M.cells(data)
    assert not wrong.any() and writes.all()
    assert not ok[0,M.CASE,0] and ok[0,M.CASE,1]
    assert weakest[0,M.CASE,0]==100*785/896


def test_both_suites_and_every_schedule_appear_in_the_movie(monkeypatch):
    monkeypatch.setattr(M,"sample",lambda data,s,i:(s,i))
    monkeypatch.setattr(M,"grid",lambda data:"grid")
    monkeypatch.setattr(M,"overview",lambda data:"overview")
    pages,holds = zip(*M.scenes(None))
    assert pages[:-2]==tuple((s,i) for s in range(2) for i in range(29))
    assert holds[M.CASE]==holds[M.CASE+29]==4*M.FPS
    assert sum(holds)<=55*M.FPS
