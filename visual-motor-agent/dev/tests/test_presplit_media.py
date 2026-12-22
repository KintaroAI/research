import numpy as np
import pytest

import presplit_media as M


def recording(n=64):
    d = dict(chosen=np.full(n,2,np.uint8),writes=np.full(n,1,np.uint8),
             ticks=np.array([0,n]),counts=np.array([[0,0,0,0,0],[0,0,32,0,0]]),parent=-1)
    for k in ("incorporated","split","promoted","requests"):
        d[k] = np.zeros(n,bool)
    d["incorporated"][:32] = True
    d["promoted"][63] = True
    return d


def test_additions_are_attributed_to_source_and_shown_only_when_confirmed():
    q = M.audit(np.full(64,2),recording(),True)
    assert np.flatnonzero(q.changes).tolist()==[63]
    assert q.total[62]==0 and q.total[63]==32
    assert q.mixed.sum()==31 and q.wrong.sum()==0
    assert q.by_key[2]==32


def test_seed_is_counted_once():
    d = recording()
    d["split"][0] = True
    d["chosen"][:] = 4
    d["writes"][:] = 3
    d["parent"] = 1
    d["counts"][1] = [0,0,0,0,32]
    q = M.audit(np.full(64,5),d,True)
    assert q.when==1 and q.changes[0]==1 and q.changes[-1]==31
    assert q.total[-1]==32


def test_immediate_wrong_key_with_idle_writer():
    d = recording()
    d["promoted"][:] = False
    d["incorporated"][:] = True
    d["writes"][:] = 4
    d["counts"][1,2] = 64
    q = M.audit(np.full(64,5),d,False)
    assert q.wrong.sum()==33 and q.mixed.sum()==31
    assert q.changes.sum()==64


def test_reject_claim_of_promotion_after_interruption():
    d = recording()
    d["writes"][17] = 4
    with pytest.raises(ValueError):
        M.audit(np.full(64,2),d,True)
