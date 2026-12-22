"""Task 00334. Separate learning the court from retention of old skills."""
from types import SimpleNamespace

import numpy as np

import fourth_media as M


def row(ball=22,copy=20,d=86,fixed=85,joint=60,food=45):
    base = dict(Key=dict(pct=dict(D=d,joint=joint,Discs=food)),Second=dict(pct=dict(D=fixed)))
    def objects(hits):
        return dict(ball=dict(hits=hits,misses=4,n=100))
    return base,dict(Key=objects(ball),Copy=objects(copy))


def test_new_ball_accuracy_must_beat_both_comparisons_by_two_points():
    assert M.criteria(row(),row(10))==(True,True)
    assert M.criteria(row(21),row(10))==(False,True)
    assert M.criteria(row(22),row(21))==(False,True)
    assert M.criteria(row(23),row(21))==(True,True)
    assert M.rate(row()[1]["Key"])==22


def test_retention_uses_its_own_opening_per_method_and_all_floors():
    start = row(10,d=88,fixed=87)
    assert M.criteria(row(),start)==(True,True)
    for change in (row(joint=59.99),row(food=44.99),row(d=85.99),row(fixed=84.99)):
        assert M.criteria(change,start)==(True,False)
    assert M.criteria(row(d=79.99),row(10,d=80))==(True,False)


def test_first_open_court_uses_all_24_observations_and_the_correct_future(monkeypatch):
    frames = np.arange(2*100).reshape(2,100)
    monkeypatch.setattr(M.E,"recording",lambda seed:(SimpleNamespace(frames=frames),[1,0],[32,45]))
    a,b = M.first_case()
    np.testing.assert_array_equal(a,np.arange(109,133))
    np.testing.assert_array_equal(b,np.arange(133,141))


def test_real_time_excerpt_includes_first_write_to_slot_two_and_full_return(monkeypatch):
    monkeypatch.setattr(M,"forecast",lambda d,t,h=8:("forecast",t,h))
    monkeypatch.setattr(M,"event",lambda d,t:("event",t))
    for name in ("trajectory","older","exposure"):
        monkeypatch.setattr(M,name,lambda d,n=name:n)
    writes = np.ones(M.I.LENGTH,dtype=np.uint8)
    writes[:32] = 3
    writes[0] = 2
    pages,holds = zip(*M.scenes(SimpleNamespace(writes=writes)))
    assert all(("forecast",t,8) in pages for t in M.I.SAVES)
    assert all(("forecast",M.I.LENGTH,h) in pages for h in range(1,9))
    for t in (1,33):
        assert holds[pages.index(("event",t))]>1
    assert ("event",M.I.LENGTH) in pages
    assert sum(holds)<=55*M.FPS
