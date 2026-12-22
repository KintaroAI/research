"""Task 00302. Show alternatives even when they were not selected."""
from types import SimpleNamespace

import numpy as np
import pytest

import vectors_media as M


def data():
    future = np.broadcast_to(np.arange(1,9,dtype=np.uint8)[:,None,None],(8,64,64))
    d = SimpleNamespace(clips={},truth={},original={})
    for w in M.WORLDS:
        for a in (0,3) if w!="Discs" else (0,):
            key = w,a
            d.truth[key] = future[0],future+100+a
            d.original[key] = future+20+a
            for j,name in enumerate(M.ARMS):
                d.clips[name,500,key] = future+40+j*20+a,j%2
    return d


def test_predictions_differ_from_the_decision():
    d = data()
    for a,step in ((3,None),(0,None),(3,1),(3,8)):
        image = M.stage(d,500,age=a,step=step).image
        for j,w in enumerate(M.WORLDS):
            h = (step or M.HORIZON[w])+(a if w!="Discs" else 0)
            row = [image.getpixel((2*x,2*(206+129*j)))[0] for x in M.X]
            assert row==[1,20+h,40+h,60+h,80+h,100+h]


@pytest.mark.parametrize("alone,routed,label",[(18,6,"Below 80% alone"),(85,70,"Routing drops"),(80,80,"Both D scores")])
def test_diagnosis_distinguishes_acquisition_and_routing(alone,routed,label):
    r = {mode:{"pct":{"D":value}} for mode,value in (("First",6),("Second",alone),("Auto",routed))}
    text = M.diagnosis(r)
    assert label in text
    assert f"{alone-6:+.2f}" in text and f"{routed-alone:+.2f}" in text


def test_timeline_covers_all_snapshots(monkeypatch):
    monkeypatch.setattr(M,"stage",lambda d,t,age=3,step=None: (t,age,step))
    monkeypatch.setattr(M,"curves",lambda *a: None)
    monkeypatch.setattr(M,"summary",lambda *a: None)
    frames = list(M.scenes(None))
    assert [p for p,n in frames[:8]]==[(t,3,None) for t in M.SAVES]
    assert [p for p,n in frames[8:16]]==[(96000,3,h) for h in range(1,9)]
    assert sum(n for _,n in frames)<=55*M.FPS
