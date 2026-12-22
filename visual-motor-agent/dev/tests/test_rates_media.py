"""Task 00309. Distinguish passing once from passing all later readings."""
import pytest

import rates_media as M


@pytest.mark.parametrize("success,expected",[
    ((),(None,None)),
    ((6000,24000,48000,96000),(6000,24000)),
    ((3000,12000,24000,48000),(3000,None)),
    ((96000,),(96000,96000)),
])
def test_first_and_sustained_success(success,expected):
    assert M.acquisition({t:t in success for t in M.SAVES})==expected


def test_food_and_letters_must_pass_together():
    p = {"D":80,"joint":60,"Discs":45}
    assert M.passed(p)
    for k in p:
        assert not M.passed({**p,k:p[k]-.01})


def test_trajectory_and_24k_forecast_steps(monkeypatch):
    monkeypatch.setattr(M,"forecasts",lambda data,tick,age=3,step=None:(tick,age,step))
    monkeypatch.setattr(M,"speed",lambda data:None)
    monkeypatch.setattr(M,"detail",lambda data:None)
    shots = list(M.scenes(None))
    assert sum(n for _,n in shots)<55*M.FPS
    frames = [view for view,n in shots if view is not None]
    assert frames[:len(M.SAVES)]==[(t,3,None) for t in M.SAVES]
    assert frames[len(M.SAVES):-1]==[(24000,3,h) for h in range(1,9)]
    assert frames[-1]==(24000,0,None)
