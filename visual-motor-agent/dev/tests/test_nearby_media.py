from types import SimpleNamespace

import numpy as np
import pytest

import nearby_media as M


def test_gold_marks_exactly_the_three_changed_successors_at_both_ages():
    d,f = M.cross_data.exam("D"),M.nearby_inputs.exam()
    pair = M.paired(d,f)
    for a in M.AGES:
        np.testing.assert_array_equal(pair.cells,np.flatnonzero(pair.answers["D",a]!=pair.answers["F",a]))
        np.testing.assert_array_equal(pair.pages["D",a][1],pair.pages["F",a][1])
    assert len(pair.changes)==3
    with pytest.raises(ValueError):
        M.paired(d,d)


def test_inherited_and_first_f_writes_are_tallied_by_source():
    keys = np.full(140,2,np.uint8)
    writes = np.ones(140,np.uint8)
    keys[:10],writes[:10] = 1,0
    keys[10:50],writes[10:50] = 255,3
    sums = np.ones((2,4,2))
    sums[1,2] = [1,-1]
    tr = M.accounting(keys,writes,np.zeros(60,np.uint8),sums)
    np.testing.assert_allclose(tr.cosine,[1,0])
    assert (tr.status[:10]==M.B.LOST).all()
    assert (tr.status[31:]==M.B.KEPT).sum()==32
    assert tr.inherited==32
    keys[-1] = 0
    with pytest.raises(ValueError):
        M.accounting(keys,writes,np.zeros(60,np.uint8),sums)


@pytest.mark.parametrize("ticks",[M.C.SHORT,M.C.SAVES])
def test_movie_shows_both_ages_and_first_retained_example(monkeypatch,ticks):
    tr = SimpleNamespace(keys=np.full(ticks[-1],255,np.uint8),
                         writes=np.full(ticks[-1],3,np.uint8),status=np.zeros(ticks[-1],int))
    tr.keys[670] = 2
    tr.writes[100:150] = 1
    tr.writes[900:990] = 1
    tr.status[900:932] = M.B.KEPT
    d = SimpleNamespace(trace=tr,ticks=ticks)
    monkeypatch.setattr(M,"board",lambda d,t,age=3:(t,age))
    monkeypatch.setattr(M,"event",lambda d,t:t)
    for name in ("trajectory","report"):
        monkeypatch.setattr(M,name,lambda d:None)
    pages,holds = zip(*M.scenes(d))
    assert 101 in pages and 671 in pages and 901 in pages
    assert (ticks[-1],0) in pages and (ticks[-1],3) in pages
    assert sum(holds)<55*M.FPS
