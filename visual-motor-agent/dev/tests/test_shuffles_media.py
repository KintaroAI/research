import numpy as np
import pytest

import shuffles_media as M


def test_block_span_counts_the_31_preceding_frames():
    assert M.origin(44)=="Court + shuffle"
    assert M.origin(44,0)=="Court + F"
    assert M.origin(4096)=="Shuffle"
    assert M.origin(4158)=="Shuffle + F"
    assert M.origin(4159)=="F"
    assert M.origin(None)=="No allocation"


def test_audit_distinguishes_source_from_which_slot_changed():
    writes = np.full(M.LENGTH,4,np.uint8)
    status = np.full(M.LENGTH,M.B.SKIP)
    index = [30,31,4095,4096,4126,4127,4128,4129]
    writes[index] = [0,3,3,3,3,1,3,3]
    status[index] = M.B.KEPT
    status[4129] = M.B.LOST
    assert M.audit(writes,status)==(2,3,1,2,1)


def test_clean_reference_uses_router_results_only():
    split = np.zeros(80,bool)
    split[43] = True
    f = dict(split=split,parent=1,agreement=np.where(split,.98,-1),required=np.where(split,.97,-1),
             rejected=np.zeros(80,bool))
    r = M.allocations(f)
    assert r.when==44 and r.checks[44][2]
    with pytest.raises(ValueError):
        M.allocations(dict(split=split,parent=-1))
