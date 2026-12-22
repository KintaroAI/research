"""Task 00317. Check the threshold, score and visit annotations."""
import numpy as np
import pytest

import reorder_media as M


@pytest.mark.parametrize("arm,best",[("Quarter",.75),("Half",.50)])
def test_exact_improvement_is_not_enough_to_switch(arm,best):
    scores = np.array([[2.,2.,1.],[best,2.,1.]],np.float32)
    path = np.array([2,2])
    offer = M.offer(arm,path,scores,1)
    assert (offer.previous,offer.best,offer.gain,offer.chosen)==(2,0,1-best,2)
    scores[1,0] -= .001
    with pytest.raises(ValueError):
        M.offer(arm,path,scores,1)
    assert M.offer(arm,np.array([2,0]),scores,1).chosen==0


def test_margin_free_ties_follow_copy_order_and_do_not_imply_gain():
    path = np.array([2,0])
    row = M.offer("Three",path,np.zeros((2,3)),1)
    assert row.best==0 and row.gain is None
    visual = M.offer("Near",np.array([2,1]),np.zeros((2,3)),1)
    assert visual.best==0 and visual.chosen==1


def test_transfer_uses_every_required_reading_and_excludes_first_visit_mean():
    scores = {(arm,t):dict(joint=value,D=80,Discs=45) for arm,value in (("Three",60),("Quarter",70))
              for t in M.SAVES}
    for t in M.SAVES:
        if t<264000:
            scores["Quarter",t]["joint"] = 0
    row = M.comparison(scores,"Quarter")
    assert row.transfer and row.mean==70 and row.difference==10 and row.passed==30
    scores["Quarter",264000]["D"] = 79.99
    row = M.comparison(scores,"Quarter")
    assert not row.transfer and row.passed==29 and row.mean==70
    scores["Quarter",264000]["D"] = 80
    scores["Quarter",M.ENDS[-1]]["joint"] -= .01
    assert not M.comparison(scores,"Quarter").transfer


def test_failure_codes_keep_all_simultaneous_misses():
    assert not M.failures(dict(joint=60,D=80,Discs=45))
    assert M.failures(dict(joint=59,D=79,Discs=44))=="JDF"
    assert M.failures(dict(joint=59,D=80,Discs=44))=="JF"


def test_fixed_writer_matching_includes_both_return_visits():
    path = np.repeat([2,1,0,2,1],[n for _,_,n in M.VISITS])
    assert M.agreement(path)==1632
    assert M.agreement(np.zeros_like(path))==720
    path[-240:] = 0
    assert M.agreement(path)==1632-240


def test_video_includes_every_reading_and_holds_the_arrival(monkeypatch):
    monkeypatch.setattr(M,"snapshot",lambda data,t:t)
    for name in ("arrival","allocation","table"):
        monkeypatch.setattr(M,name,lambda data:None)
    scenes = list(M.scenes(None))
    assert [s for s,n in scenes if s is not None]==list(M.SAVES)
    assert all(dict(scenes)[t]>M.FPS for t in (*M.ENDS,240500,264000))
    assert sum(n for s,n in scenes)<55*M.FPS
