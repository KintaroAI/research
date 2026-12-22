"""Task 00303. Keep the chosen forecast and count comparison on a common clock."""
from types import SimpleNamespace

import numpy as np
from PIL import ImageColor

import interval_media as M


def example():
    unit = np.ones((64,64),np.uint8)
    frames = np.arange(32,dtype=np.uint8)[:,None,None]*unit
    models = np.stack([frames[24:]+k for k in (40,80,120)])
    jumps = np.full((3,8),-1,int)
    jumps[2] = [0,0,0,0,0,0,1,1]
    return SimpleNamespace(name="Alternating",index=3,board=0,duration=6,age=3,
        offsets=np.repeat([-2,-1,0,1,2],[10,10,5,6,1]),
        period=np.array([0,0,10]),jumps=jumps,missing=np.array([False,False,True]),
        rules=[(frames,models,np.zeros((3,8),int))]*2)


def test_seventh_forecast_matches_thirtieth_zero_based_tape_index():
    p = M.stage(example())
    for y in (260,366):
        values = [p.image.getpixel((2*x,2*y))[0] for x in M.X]
        assert values==[23,70,110,150,30]


def test_timing_color_distinguishes_fallback_and_count_mistakes():
    s = example()
    p = M.stage(s)
    for t,y,expected in ((0,475,M.NOTE),(0,502,M.GOOD),(1,502,M.BAD),(6,502,M.GOOD),(7,502,M.BAD)):
        assert p.image.getpixel((2*(263+88*t-26),2*y))==ImageColor.getrgb(expected)


def test_first_ten_cases_of_all_three_schedules_appear_in_order(monkeypatch):
    samples = {name:list(range(10*i,10*i+10)) for i,name in enumerate(M.DEMOS)}
    monkeypatch.setattr(M,"stage",lambda row: row)
    monkeypatch.setattr(M,"comparison",lambda *a: None)
    frames = list(M.scenes(samples,None))
    assert [p for p,_ in frames[:-1]]==list(range(30))
    assert sum(n for _,n in frames)<=55*M.FPS


def test_coverage_and_joint_use_distinct_denominators():
    row = {"A":{"total":1600},"covered":80,"joint":{"correct":17,"total":25},"mean":73.4}
    assert M.metric(row,"coverage")==80
    assert M.metric(row,"joint")==68
    assert M.metric(row,"mean")==73.4
