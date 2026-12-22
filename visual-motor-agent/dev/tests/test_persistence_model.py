"""A reversal cannot count twice or use its own eventual outcome."""
import numpy as np
import pytest

from persistence_check import events
from persistence_data import calendar
from persistence_model import Gate
from persistence_run import follow


def play(model,side):
    # For side 1 the spare has lower error.
    model.update(side,side,1-side,.5)


@pytest.mark.parametrize("rapid",[True,False])
def test_adaptive_changes_only_after_resolution(rapid):
    model = Gate(shortcut=2,adaptive=True)
    for side in (0,1,0):
        for _ in range(3):
            play(model,side)
        assert model.path == 1-side
        play(model,side)
    assert model.count == 3
    for _ in range(2):
        play(model,1)
    assert model.path == 1 and model.count == 3
    for _ in range(2):
        play(model,int(rapid))
    assert model.count == 3+rapid
    # On a failed challenge recovery is not a fresh positive observation.
    for _ in range(8):
        play(model,int(rapid))
    assert model.count == 3+rapid and model.path == int(rapid)


def test_last_eight_only():
    gate = Gate(shortcut=2,adaptive=True)
    for i in range(3):
        for _ in range(4):
            play(gate,i%2)
    for i in range(6):
        for k in (1,1,0,0,0,0):
            play(gate,k)
    assert gate.count == 2 and not gate.allow


def test_any_bad_cue_voids_the_shortcut():
    gate = Gate(shortcut=2)
    for cue in (0,1,0):
        gate.update(cue,0,1,.5)
        assert gate.path == 1
    gate.update(0,0,1,.5)
    assert gate.path == 0


def test_later_outcome_cannot_change_current_forecast():
    a = [[0,1]]*8
    b = a[:1]+[[1,0]]*7
    x,y = [follow(Gate(shortcut=2),[0]*8,obs,.5) for obs in (a,b)]
    assert list(x[0,:2]) == list(y[0,:2]) == [1,1]
    assert x[0,2] != y[0,2]


def test_calendar_invariants():
    for seed in range(4):
        row = calendar(seed)
        bits = np.zeros(3072,int)
        _,starts,a,b = events(dict(row,right=bits,shuffled=bits))
        assert len(starts) == 52 and sum(b-a) == 240
        assert bool(row["rapid"][0]) == bool(seed%2)


def test_wrong_shortcut_setting_rejected():
    with pytest.raises(ValueError):
        Gate(shortcut=3,adaptive=True)
