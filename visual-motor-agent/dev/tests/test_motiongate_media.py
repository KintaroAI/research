from types import SimpleNamespace

import numpy as np
import pytest

import motiongate_media as M


def test_tie_breaks_and_accepted_blocks_do_not_enter_closest_rejection():
    checks = {200:(.75,1,False),50:(.5,1,False),90:(.75,1,False),250:(1,1,True)}
    assert M.closest(checks)==90
    assert M.closest({250:checks[250]}) is None


def test_first_e_steps_are_not_breakout_updates():
    writes = np.r_[np.full(11,2),np.full(31,3),np.zeros(64,int)]
    keys = np.r_[np.full(11,3),np.full(31,255),np.ones(64,int)]
    prefix = np.full(24,3)
    r = SimpleNamespace(writes=writes,keys=keys,when=43)
    assert M.activity(r,prefix,106)==(64,75,64,32,0)
    r.when = None
    assert M.activity(r,prefix,42)==(0,11,0,0,0)
    with pytest.raises(ValueError):
        M.activity(r,prefix,107)


def test_no_release_never_counts_familiar_slot_as_court():
    r = SimpleNamespace(writes=np.zeros(88,int),keys=np.zeros(88,int),when=None)
    assert M.activity(r,np.full(16,3),88)==(57,88,0,0,31)
