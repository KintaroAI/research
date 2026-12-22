from copy import deepcopy

import numpy as np
import pytest

from band_data import CUTOFF, kinds, split, strips
from band_model import Router, brighter_right, follow, preference
from confirm_model import decide


def colors(right):
    pixels = np.full((len(right),2,64),22,np.uint8)
    for row,bit in zip(pixels,right,strict=True):
        row[:,32*bit:32*bit+32] = 42
    return pixels


def snapshot():
    return dict(band=dict(counts={0:[40,10,40,30]}, first={0:False}),
                active={0:-1},streaks={0:0},rows=6000)


@pytest.mark.parametrize("test", [True,False])
def test_whole_strips_are_shuffled_only_in_the_pool(test):
    a,b,c = strips(test)
    labels = kinds(test)
    choose = np.isin(labels,("R","N")) & (np.arange(len(a)) >= (0 if test else CUTOFF))
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(b[~choose],c[~choose])
    assert sorted(x.tobytes() for x in b[choose]) == sorted(x.tobytes() for x in c[choose])
    assert not np.array_equal(b[choose],c[choose])
    assert np.mean(brighter_right(b[choose]) == (labels[choose] == "N")) == pytest.approx(.75,abs=.04)


def test_edge_cannot_erase_a_symbol():
    page = np.full((1,64,64),22,np.uint8)
    band = colors([1])
    np.testing.assert_array_equal(split(page,band),band)
    assert np.all(page == 22)
    page[0,-1,8] = 225
    with pytest.raises(ValueError):
        split(page,band)
    with pytest.raises(ValueError):
        brighter_right(page[:,-2:]*0)


def test_association_requires_both_paths_and_a_clear_preference():
    assert preference([31,0,32,32]) is None
    assert preference([50,21,50,30]) is None
    assert preference([50,20,50,30]) is True
    assert preference([50,30,50,20]) is False


def test_count_only_trusted_outcomes_and_never_calibrate_on_exam():
    r = Router(colors([0,1,1,1,1]), True)
    for i,current in enumerate([-1,0,-1,0]):
        r.step(i,0,current,0,0. if i < 2 else 2.,0. if i < 2 else 2.,1.)
    assert r.state["counts"] == {0:[1,0,1,1]}
    before = deepcopy(r.state)
    frozen = Router(colors([1]),True,r.state,evaluate=True)
    frozen.step(0,0,0,0,0.,0.,1.)
    assert frozen.state == r.state == before


@pytest.mark.parametrize("enabled, bits, onset", [
    (True,[1,1,1,1,1],2), (False,[1,1,1,1,1],4),
    (True,[0,1,1,1,1],4), (True,[1,0,1,1,1],4)])
def test_one_chance_to_shorten_a_streak_and_no_peek(enabled,bits,onset):
    s = snapshot()
    n = len(bits)
    def replay(stimulus):
        return follow(colors(stimulus),enabled,s,range(n),[0]*n,[2.]*n,[0.]*n,1.)
    path = replay(bits)
    assert path.tolist() == [-1]*onset+[0]*(n-onset)
    for i in range(n):
        changed = replay(bits[:i]+[1-x for x in bits[i:]])
        np.testing.assert_array_equal(path[:i+1],changed[:i+1])
    assert s == snapshot()


def test_interruptions_keep_pending_wins_but_ties_clear_them():
    r = Router(colors([1,0,1,1,1]),True,snapshot()["band"],evaluate=True)
    for i,s,w,x,y in [(0,0,0,2.,0.),(1,3,0,0.,1.),(2,0,1,2.,0.)]:
        result = r.step(i,s,-1,w,x,y,1.)
        assert result.learn == decide(4,s,-1,w,x,y,1.).learn
    assert result.after == 0 and result.streak == 0
    r.step(3,0,-1,0,2.,0.,1.)
    assert r.state["first"][0]
    r.step(4,0,-1,1,2.,2.,1.)
    assert not r.state["first"][0]


def test_estimated_direction_can_reverse_and_work_in_either_direction():
    s = snapshot()
    s["band"]["counts"][0] = [40,30,40,10]
    order = [2,4,1,3,0]
    out = follow(colors([1,1,0,1,0]),True,s,order,[0]*5,[0,0,2,0,2],[2,2,0,2,0],1.)
    assert out[order].tolist() == [-1,-1,0,0,-1]
