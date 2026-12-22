from types import SimpleNamespace

import numpy as np

import journey_media as M


def test_arrival_keeps_breakout_prefix_and_marks_each_switch():
    labels = np.repeat([6,5,4],[4096,500,64])
    mixed = M.mixed(labels)
    assert mixed.sum()==93
    assert mixed[0] and not mixed[31] and mixed[4096] and not mixed[4127]
    assert mixed[4596] and not mixed[4627]
    assert not M.mixed(np.full(32,4)).any()


def test_keys_and_weights_assessed_by_source_and_recruitment_tick():
    labels = np.repeat([6,5],[64,96])
    ix = [2,100,101,102]
    keys = np.full(len(labels),255)
    keys[ix] = [1,4,2,4]
    writes = np.full(len(labels),4)
    writes[ix] = [0,3,1,3]
    status = np.full(len(labels),M.B.SKIP)
    status[ix] = [M.B.LOST,M.B.KEPT,M.B.KEPT,M.B.LIVE]
    r = SimpleNamespace(when=101,keys=keys,writes=writes,included=keys<255,status=status)
    z = M.classify(r,labels)
    assert z["before"].sum()==100
    assert np.flatnonzero(z["mixed_keys"]).tolist()==[2]
    assert np.flatnonzero(z["wrong_keys"]).tolist()==[101]
    assert np.flatnonzero(z["correct"]).tolist()==[100]
    assert np.flatnonzero(z["wrong"]).tolist()==[101]


def test_scene_cut_does_not_invent_a_cold_start_and_stays_in_recording():
    z = np.zeros(6000,bool)
    r = SimpleNamespace(cold=z,evicted=np.full(6000,4),promoted=z,checks={44:None},when=None)
    points = dict(M.scene_ticks(SimpleNamespace(ticks=M.SHORT,r=r)))
    assert min(points)>=1 and max(points)<=6000
    assert points[4596]==points[4597]==M.FPS
