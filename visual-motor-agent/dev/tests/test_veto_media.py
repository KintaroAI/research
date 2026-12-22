"""Task 00335. Distinguish refusal, pause, prediction and private weight changes."""
from types import SimpleNamespace

import numpy as np
import pytest

import veto_media as M


@pytest.mark.parametrize("n",[3,4])
def test_refusal_is_neither_an_admission_nor_a_paused_write(n):
    chosen = np.array([2,255,0,n-1,255],np.uint8)
    written = np.array([2,n,n,n-1,n],np.uint8)
    opening = np.zeros((n,5))
    final = opening.copy()
    final[2,:3] = 1
    rows = M.accounting(chosen,written,opening,final)
    np.testing.assert_array_equal(rows.sum(0),[3,2,1,3])
    np.testing.assert_array_equal(rows[0],[1,0,1,0])
    assert rows[n-1,1]==(2 if n==3 else 1)
    with pytest.raises(ValueError):
        M.accounting(chosen,np.where(chosen==255,0,written),opening,final)
    final[0,0] = 2
    with pytest.raises(ValueError):
        M.accounting(chosen,written,opening,final)


def test_retention_and_new_learning_are_reported_independently():
    def entry(t):
        key = dict(pct=dict(D=85,joint=65,Discs=50),ball=dict(n=100,hits=0))
        return dict(Key=key,Second=dict(pct=dict(D=86)),Copy=dict(ball=dict(n=100,hits=3)))
    arm = SimpleNamespace(scores={t:entry(t) for t in M.SAVES})
    assert M.late_counts(arm)==(7,7,0)
    arm.scores[24000]["Key"]["ball"]["hits"] = 5
    arm.scores[24000]["Second"]["pct"]["D"] = 83.9
    assert M.late_counts(arm)==(7,6,1)


def test_open_predictions_remain_visible_after_refusal(monkeypatch):
    seen = []
    monkeypatch.setattr(M,"panel",lambda p,x,y,size,image,*args:seen.append(int(image[0,0])))
    def frames(level):
        return np.full((8,64,64),level,np.uint8)
    truth = {world:(frames(0)[0],frames(1)) for world in M.SAMPLES}
    def arm(name,level):
        clips = {(500,w):(2,frames(level)) for w in M.SAMPLES}
        scores = dict(ball=dict(n=5,hits=2),paddle=dict(n=5,hits=4),pct=dict(D=80))
        return SimpleNamespace(name=name,clips=clips,scores={500:dict(Key=scores)},
                               chosen=np.full(500,255),written=np.full(500,3))
    data = SimpleNamespace(arms=(arm("Control",4),arm("Veto",7)),number=320,truth=truth)
    M.forecast(data,500)
    assert seen.count(4)==seen.count(7)==2


def test_film_shows_the_first_refusal_and_each_checkpoint(monkeypatch):
    monkeypatch.setattr(M,"event",lambda d,t:("event",t))
    monkeypatch.setattr(M,"forecast",lambda d,t,h=8:("forecast",t,h))
    monkeypatch.setattr(M,"trajectory",lambda d:"scores")
    monkeypatch.setattr(M,"exposure",lambda d:"weights")
    scenes,holds = zip(*M.scenes(None))
    assert all(("forecast",t,8) in scenes for t in M.SAVES)
    assert all(("event",t) in scenes for t in (1,2,33,M.LENGTH))
    assert sum(holds)<=55*M.FPS
