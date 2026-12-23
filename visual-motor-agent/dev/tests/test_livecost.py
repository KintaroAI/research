import numpy as np
import pytest

from livecost import measure, partition, suppliers


def test_margin_first_comparison_ties_and_no_lookahead():
    scores = np.ones((4,5,2), np.float32)
    scores[0,3] = .95
    scores[1,0] = .75
    scores[2,0] = .74
    active, decision = suppliers(scores, "Quarter")
    assert active.tolist() == [0,3,3,0]
    assert decision.tolist() == [3,3,0,0]
    scores[3,2] = .01
    assert suppliers(scores,"Quarter")[0].tolist() == active.tolist()
    scores[0,0,1] = np.nan
    with pytest.raises(ValueError):
        suppliers(scores, "Greedy", True)


def test_use_previous_error_even_if_next_forecast_is_worse():
    scores = np.ones((3,5,2), np.float32)
    scores[0,1] = [0, .75]
    scores[0,2] = [1, .5]
    scores[1,1,1] = .25
    a, b = [suppliers(scores, "Greedy", p)[0] for p in (False,True)]
    assert a.tolist() == [0,1,1] and b.tolist() == [0,2,1]
    groups, share = measure(scores,a,b,partition(np.array([0]*32+[2]*24+[1]*8)))
    assert groups["all"]["original"] == 750
    assert groups["all"]["pixels"] == 1000
    assert groups["all"]["changed"] == 1
    assert groups["all"]["best"] == pytest.approx(1750/3)
    assert share == pytest.approx(100*1.25/2.25)


@pytest.mark.parametrize("start,group", [(1,"context"),(23,"context"),(24,"target"),
                                           (25,"target"),(31,"target"),(32,"pure")])
def test_scope_of_the_first_window(start, group):
    masks = partition(np.array([0]*start + [1]*(32-start)))
    assert [k for k,v in masks.items() if v[0]] == ["all",group]


def test_short_visits_and_target_precedence():
    labels = np.zeros(64,np.uint8)
    labels[[13,24]] = 2
    masks = partition(labels)
    assert masks["target"].tolist() == [True,False,False]
    assert masks["context"].tolist() == [False,True,False]
    assert masks["pure"].tolist() == [False,False,True]
