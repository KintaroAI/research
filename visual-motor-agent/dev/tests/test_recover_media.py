import numpy as np
import pytest

import recover_media as M


def test_previous_unconfirmed_e_steps_are_separate():
    w = np.r_[np.full(11,2),np.full(89,3),np.zeros(70,int)]
    c = M.accounting(w,np.full(48,2),50)
    assert (c.kept,c.lost,c.live)==(32,11,38)
    assert c.confirmed.min()==164 and c.mixed.sum()==62


def test_refuse_credit_for_mixed_windows():
    writes = np.r_[np.full(50,3),np.zeros(70,int)]
    with pytest.raises(ValueError):
        M.accounting(writes,np.zeros(0,int),50)


def test_last_incoming_change_matches_recorded_motion():
    frames = np.zeros((31+64,1,1),np.uint8)
    order = np.arange(64)
    q = {k:np.full(64,-1.) for k in ("agreement","required","cosine","near","far")}
    q["requests"] = np.ones(64,bool)
    q["armed"] = q["cede"] = np.zeros(64,bool)
    for k,v in dict(agreement=.8,required=.98,cosine=.25,near=0,far=0).items():
        q[k][-1] = v
    rows,runs = M.opportunities(q,frames,order)
    assert not runs and rows[64].reason=="Motion"
    frames[-1] = 255
    with pytest.raises(AssertionError):
        M.opportunities(q,frames,order)
