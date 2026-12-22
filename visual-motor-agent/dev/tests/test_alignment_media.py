"""Task 00298. A hold consumes part of the original horizon."""
import numpy as np
import pytest

import alignment_media as M


def data(copies):
    t = np.arange(1,9,dtype=np.uint8)[:,None,None]
    truth = np.broadcast_to(150+t,(8,64,64))
    x = np.full((64,64),10,np.uint8)
    forecasts = np.empty((3,2,8,64,64),np.uint8)
    for j,h in enumerate((0,copies,3)):
        for m in (0,1):
            forecasts[j,m] = np.where(t<=h,x,30+50*m+t-h)
    return x,truth,forecasts


@pytest.mark.parametrize("copies",[0,1,2,3])
def test_clock_spends_each_hold_before_using_the_shifted_prediction(copies):
    x,truth,forecasts = data(copies)
    row = M.example("D replace",x,truth,forecasts,copies,1)
    for h in (1,4,7,8):
        expected = [10]
        for n in (0,copies,3):
            assert M.clock(h,n)==("Held copy" if h<=n else f"Model +{h-n}")
            expected.append(10 if h<=n else 80+h-n)
        expected.append(150+h)
        image = M.stage([row],h,0).image
        assert [image.getpixel((2*u,422)) for u in M.X]==[(v,)*3 for v in expected]


def test_inconsistent_held_frame_is_rejected():
    x,truth,forecasts = data(3)
    forecasts[1,0,1] += 1
    with pytest.raises(AssertionError):
        M.example("A shift",x,truth,forecasts,3,0)


def test_every_age_and_horizon_precedes_the_stream_and_summary(monkeypatch):
    monkeypatch.setattr(M,"stage",lambda rows,h,age=None: (age,h))
    monkeypatch.setattr(M,"comparison",lambda *a: None)
    frames = list(M.scenes([None]*7,None,None))
    assert [p for p,_ in frames[:-2]]==[(age,h) for age in range(7) for h in range(1,9)]
    assert frames[-2][0]==(None,7)
    assert sum(n for _,n in frames)<=55*M.FPS
