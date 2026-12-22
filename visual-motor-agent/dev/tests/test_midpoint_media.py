"""Task 00299. Keep the forecast step, target time and model choice distinct."""
from types import SimpleNamespace

import numpy as np

import midpoint_media as M


def sample():
    # Give the four policies distinct grays at each displayed horizon.
    image = np.ones((64,64),np.uint8)
    values = np.arange(1,9,dtype=np.uint8)[:,None,None]*image
    frames = np.stack([values+i for i in (20,40,60,80)])
    return SimpleNamespace(period=7,age=0,copies=3,selected=0,last=image,actual=values+100,frames=frames)


def test_target_and_middle_have_different_clipping_limits():
    row = sample()
    assert M.clock(row,7)==(7,4,8,7)
    assert M.clock(row,1)==(1,0,0,0)
    assert "+10" in M.interval(row,7)
    row.period,row.copies = 0,0
    assert M.clock(row,7)==(7,7,7,7)


def test_all_displayed_forecasts_use_the_original_target_time():
    row = sample()
    views = {(7,0,w):row for w in ("A","D")}
    image = M.stage(views,7,0,7).image
    for y in (178,289):
        values = [image.getpixel((2*x,2*y)) for x in M.X]
        assert values==[(v,)*3 for v in (1,27,47,67,87,107)]


def test_video_shows_all_ages_for_each_period_and_each_first_horizon(monkeypatch):
    monkeypatch.setattr(M,"stage",lambda views,d,a,h: (d,a,h))
    monkeypatch.setattr(M,"comparison",lambda *a: None)
    monkeypatch.setattr(M,"detail",lambda *a: None)
    frames = list(M.scenes(None,None))
    stages = [f for f,_ in frames[:-2]]
    assert stages[:8]==[(7,0,h) for h in range(1,9)]
    assert {(d,a) for d,a,h in stages if h==7}=={(d,a) for d in (5,7,9) for a in range(d)}
    assert sum(n for _,n in frames)<=55*M.FPS
