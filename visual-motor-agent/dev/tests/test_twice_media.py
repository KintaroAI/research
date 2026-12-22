from types import SimpleNamespace

import numpy as np
import pytest

import twice_media as M


def row(passed=True,release=False,reason="Exception"):
    return SimpleNamespace(ok=release,passed=passed,reason=reason)


def test_two_blocks_arm_then_confirm_or_fail():
    on = np.zeros(64,bool)
    on[31:63] = True
    req = np.ones(64,bool)
    for follow,status in ((row(release=True),"Release"),(row(False,False,"Motion"),"Failed")):
        assert M.intervals(req,on,{32:row(),64:follow})==[(32,64,status)]
    with pytest.raises(ValueError):
        M.intervals(req,on,{32:row(),64:row()})


def test_interruption_clears_bit_and_last_unconfirmed_pass_is_pending():
    req = np.ones(73,bool)
    req[40] = False
    on = np.zeros_like(req)
    on[31:40] = on[-1] = True
    assert M.intervals(req,on,{32:row(),73:row()})==[(32,41,"Interrupted"),(73,None,"Pending")]
    on[40] = True
    with pytest.raises(ValueError):
        M.intervals(req,on,{32:row(),73:row()})


def test_strict_agreement_can_release_immediately():
    req = np.ones(32,bool)
    on = np.zeros(32,bool)
    assert M.intervals(req,on,{32:row(True,True,"Standard")})==[]
    with pytest.raises(ValueError):
        M.intervals(req,on,{32:row(True,True)})
