"""Task 00298. Held steps and represented time on exactly aligned forecasts."""
import numpy as np
import pytest

from alignment_run import extension,shift,join
from alignment_scores import track,passes


def video(starts):
    x = np.zeros((24,64,64),np.uint8)
    for t in starts:
        x[t:,0,0] += 1
    return x


def test_two_complete_equal_intervals_and_current_age():
    histories = np.stack([video(t) for t in ([2,9,16,23],[8,15,22],[7,14,21],
                                               [6,13,20],[16,23],[6,14,23],[17,20,23],[])])
    assert extension(histories).tolist()==[3,2,1,0,0,0,0,0]
    with pytest.raises(ValueError):
        extension(histories[:,:23])


def test_first_forecast_after_the_shift_keeps_its_physical_time():
    x = np.broadcast_to(np.arange(24)[None,:,None,None],(4,24,2,2))
    y = np.broadcast_to(np.arange(100,108)[None,:,None,None],(4,8,2,2))
    k = np.arange(4,dtype=np.uint8)
    for j,(a,b) in enumerate(zip(shift(x,k),join(x,y,k))):
        assert a[:,0,0].tolist()==list(range(j,24))+[23]*j
        assert b[:,0,0].tolist()==[23]*j+list(range(100,108-j))
        assert b[6,0,0]==106-j


def test_matured_costs_and_exact_ties():
    x = np.zeros((4,2,64,64),np.uint8)
    x[0,0],x[2,1] = 255,255
    observed = np.zeros((4,64,64),np.uint8)
    assert track(x,observed,0).tolist()==[0,1,1,0]
    x[-1] = 100
    assert track(x,observed,0).tolist()==[0,1,1,0]


def test_earliest_age_cannot_hide_later_regression():
    def result(gained,other):
        return dict(joint=dict(by_age=[gained,other]+[1000]*5),
                    Discs=dict(food=dict(hits=1000)),Stream=dict(misses=1000-gained))
    ref = result(0,1000)
    assert passes(dict(Raw=ref,Alignment=result(600,900)))
    assert not passes(dict(Raw=ref,Alignment=result(500,900)))
    assert not passes(dict(Raw=ref,Alignment=result(600,880)))
