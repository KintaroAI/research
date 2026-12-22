"""Task 00301. Challenge the independent display clock and autonomous second event."""
import numpy as np
import pytest

import events_check as E


@pytest.mark.parametrize("width,covered",[(5,5),(7,7),(9,5)])
def test_normalization_matches_an_observed_age_three_clip(width,covered):
    history,_ = E.boards("D",width)
    x,period,age,steps = E.clock(history[::128])
    expected = E.boards("D",7)[0][384]
    for i in range(width):
        if i<covered:
            np.testing.assert_array_equal(x[i],expected)
            assert (period[i],age[i])==(width,i)
            np.testing.assert_array_equal(steps[i],(np.arange(1,9)+i)//width)
        else:
            assert (period[i],age[i])==(0,0)
            np.testing.assert_array_equal(x[i],history[128*i])
            assert (steps[i]==-1).all()


def test_incomplete_unequal_or_short_runs_keep_original_clock():
    rows = [np.repeat(np.arange(len(lengths)),lengths) for lengths in
            ((5,12,7),(6,7,6,5),(12,3,3,6))]
    x = np.array(rows,np.uint8)[:,:,None]
    observed,period,age,steps = E.clock(x)
    np.testing.assert_array_equal(x,observed)
    assert not period.any() and not age.any() and (steps==-1).all()
    with pytest.raises(ValueError):
        E.clock(x[:,:23])


def test_continuation_feeds_rounded_forecast_and_drops_oldest_display():
    x = np.repeat(np.array([[10,20,30,40],[11,21,31,41]],np.uint8),[6,7,7,4],axis=1)
    y = np.array([67,180],np.uint8)
    expected = np.repeat(np.array([[20,30,40,67],[21,31,41,180]],np.uint8),[6,7,7,4],axis=1)
    np.testing.assert_array_equal(E.imagine(x,y),expected,strict=True)
    with pytest.raises(ValueError):
        E.imagine(x,y.astype(np.float32))


def test_hold_stops_after_first_transition_and_raw_rows_are_unchanged():
    raw = np.arange(32,dtype=np.uint8).reshape(2,2,8)
    first = np.array([[42,43],[44,45]],np.uint8)
    when = np.array([[0,1,1,1,1,1,2,2],[-1]*8])
    held,events = E.assemble(raw,np.array([39,40]),first,first+10,when)
    np.testing.assert_array_equal(held[0,0],[39]+[42]*7)
    np.testing.assert_array_equal(events[0,1],[39]+[43]*5+[53]*2)
    for forecast in (held,events):
        np.testing.assert_array_equal(forecast[1],raw[1])


def test_original_choice_keeps_raw_comparison_and_ignores_late_results():
    x = E.boards("A",5)[0][:2]
    canonical,period,age,_ = E.clock(x)
    old = np.ones((2,2,2),np.float32)
    old[1,0] += 1
    new = old[::-1].copy()
    data = dict(period=period,age=age,loss=new)
    path,_ = E.validate(data,x,dict(loss=old),(canonical,new))
    np.testing.assert_array_equal(path,[[1,0],[1,0],[0,1]])
    costs = np.array([[[1,0],[1,1],[0,1],[1,0]]])
    np.testing.assert_array_equal(E.feedback([0],costs),[[0,1,1,0]])
    data["loss"] = old
    with pytest.raises(AssertionError):
        E.validate(data,x,dict(loss=old),(canonical,new))


def test_transfer_and_two_change_thresholds_are_independent():
    row = {"5":dict(mean=75,joint=dict(correct=5000,by_age=[1900,100,142,1429,1429],
                                        denominators=[1907]*3+[1905]*2)),
           "9":dict(mean=75,joint=dict(correct=5000)),
           "7":dict(joint=dict(correct=95,total=100)),
           "Discs":dict(food=dict(hits=1020)),"Stream":dict(misses=90)}
    raw = {"5":dict(mean=70,joint=dict(correct=5095,total=9531)),
           "9":dict(mean=70,joint=dict(correct=5133,total=13349)),
           "Discs":dict(food=dict(hits=1000)),"Stream":dict(misses=90)}
    assert E.comparison(row,raw)==dict(transfer=True,two=True,hits=2858)
    row["5"]["joint"]["by_age"][-1] -= 1
    assert E.comparison(row,raw)==dict(transfer=True,two=False,hits=2857)
    raw["9"]["joint"]["correct"] += 1
    assert not E.comparison(row,raw)["transfer"]
