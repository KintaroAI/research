"""Check a one-shot choice after the third win, including the saved prefix."""
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from band_model import Router, follow
from confirm_model import decide


def pixels(right):
    strip = np.full((len(right), 2, 64), 24, np.uint8)
    for row, side in zip(strip, right, strict=True):
        row[:, side*32:side*32+32] += 16
    return strip


def snapshot(current=-1):
    return dict(active={0:current}, streaks={0:0}, rows=6000,
                band=dict(counts={0:[40,10,40,30]}, first={0:False}))


@pytest.mark.parametrize("current", [-1,0])
@pytest.mark.parametrize("wins", [2,3])
def test_every_pattern_and_direction(current, wins):
    rival = 0 if current == -1 else -1
    snap = snapshot(current)
    frozen = np.full(5, 2. if current == -1 else 0.)
    for pattern in product([0,1], repeat=4):
        sides = pixels((*pattern,0))
        eligible = all(x == (rival == 0) for x in pattern[:wins])
        wait = wins if eligible else 4
        route = follow(sides,True,snap,range(5),[0]*5,frozen,2.-frozen,1.,wins=wins)
        assert route.tolist() == [current]*wait+[rival]*(5-wait)
        assert snap == snapshot(current)


@pytest.mark.parametrize("support", [False,True])
def test_saved_prefix_includes_support_and_is_key_local(support):
    snap = snapshot()
    strips = pixels([int(support),1,1,1,1])
    r = Router(strips,True,snap["band"],evaluate=True,wins=3)
    for i in range(2):
        d = r.step(i,0,-1,i,2.,0.,1.)
        assert d.after == -1 and d.streak == i+1
        assert r.state["first"][0] == support
    saved = deepcopy(r.state)
    fresh = Router(strips,True,saved,evaluate=True,wins=3)
    fresh.step(2,3,3,0,0.,2.,1.)
    third = fresh.step(3,0,-1,2,2.,0.,1.)
    assert third.after == (0 if support else -1)
    assert not fresh.state["first"][0]
    if not support:
        assert fresh.step(4,0,-1,3,2.,0.,1.).after == 0
    assert saved == r.state


@pytest.mark.parametrize("reset", [(2.,2.),(.5,0.),(2.,3.)])
def test_double_or_broken_streak_never_switches(reset):
    r = Router(pixels([1]*7),True,snapshot()["band"],evaluate=True,wins=3)
    current, streak = -1,0
    for i,(x,y) in enumerate([(2.,0.)]*2 + [reset] + [(2.,0.)]*3):
        d = r.step(i,0,current,streak,x,y,1.)
        base = decide(4,0,current,streak,x,y,1.)
        assert (d.probe,d.learn) == (base.probe,base.learn)
        assert d.after == (-1 if i < 5 else 0)
        if i == 2:
            assert d.streak == 0 and not r.state["first"][0]
        current, streak = d.after, d.streak


def test_no_shortcut_in_acquisition_or_disabled_control():
    snap = snapshot()
    for enabled, t in ((True,5999),(False,6000)):
        snap["rows"] = t
        route = follow(pixels([1]*5),enabled,snap,range(5),[0]*5,[2.]*5,[0.]*5,1.,wins=3)
        assert route.tolist() == [-1,-1,-1,-1,0]
    with pytest.raises(ValueError):
        Router(pixels([1]),True,wins=1)
