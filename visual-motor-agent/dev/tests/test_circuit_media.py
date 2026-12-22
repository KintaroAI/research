import numpy as np
import pytest

import circuit_media as M


def trace(order):
    labels = np.repeat(np.array(order,np.uint8),M.VISIT)
    return labels,np.full_like(labels,255),np.full_like(labels,3)


def test_mixed_updates_may_finish_a_previous_block():
    labels,keys,writes = trace([0,1])
    keys[:10] = 1
    writes[:10] = 0
    keys[800:809] = 2
    writes[800:809] = 1
    # At an inherited streak of 62, the first two writes can be promoted
    # only after reaching a streak of 96. Here there is no such promotion.
    d = M.trace(labels,keys,writes,np.zeros(62,np.uint8))
    assert d.matrix[4,0].tolist()==[1,10,0]
    assert d.matrix[0,1].tolist()==[1,9,0]
    assert d.mixed.sum()==62 and not d.mixed[31]
    assert (d.status[:10]==M.B.LOST).all()
    keys[10:34] = 1
    writes[10:34] = 0
    d = M.trace(labels,keys,writes,np.zeros(62,np.uint8))
    assert d.matrix[4,0].tolist()==[1,31,2]
    assert (d.status[:2]==M.B.KEPT).all()


def test_first_peak_per_destination_and_opening_are_both_shown():
    labels,keys,writes = trace([0,2,0,2,0])
    for v in (2,4):
        keys[800*v:800*v+9] = 2
        writes[800*v:800*v+9] = 1
    d = M.trace(labels,keys,writes,np.zeros(48,np.uint8))
    assert M.examples(d)==[0,1,2]
    assert d.matrix[2,0].tolist()==[2,18,0]


def test_base_never_updates_and_a_missing_switch_is_rejected():
    labels,keys,writes = trace([0,1])
    keys[4] = 0
    writes[4] = 0
    with pytest.raises(ValueError):
        M.trace(labels,keys,writes,np.zeros(12,np.uint8))
    writes[4] = 3
    labels[:] = 0
    with pytest.raises(ValueError):
        M.trace(labels,keys,writes,np.zeros(12,np.uint8))


@pytest.mark.parametrize("ticks",[M.C.SHORT,M.C.SAVES])
def test_show_both_clocks_and_keep_video_under_a_minute(ticks,monkeypatch):
    d = M.trace(*trace([0,1,2,3,4,0]),np.zeros(3,np.uint8))
    d.ticks = ticks
    monkeypatch.setattr(M,"event",lambda d,i,o:(i,o))
    monkeypatch.setattr(M,"flow",lambda d:"flow")
    monkeypatch.setattr(M,"accuracy",lambda d,mode="":mode)
    monkeypatch.setattr(M,"forecasts",lambda d,t:t)
    frames,counts = zip(*M.scenes(d))
    assert frames[-2:]==("","permanent_")
    assert 6000 in frames and ticks[-1] in frames and sum(counts)<55*M.FPS
