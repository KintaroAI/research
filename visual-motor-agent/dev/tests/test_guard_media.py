from types import SimpleNamespace

import numpy as np

import guard_media as M


def test_guard_waits_for_second_block_and_counts_by_origin():
    writes = np.r_[np.full(12,0),3,np.full(95,1),np.full(64,2)]
    run,promoted,used = M.accounting(writes,3)
    assert np.flatnonzero(promoted).tolist()==[76,171]
    assert run[13]==1 and run[76]==64
    assert np.flatnonzero(used).tolist()==[*range(13,45),*range(108,140)]


def test_only_the_writable_keys_get_promoted_on_return():
    writes = np.repeat(np.arange(5,dtype=np.uint8),64)
    run,promoted,used = M.accounting(writes,4)
    assert np.flatnonzero(promoted).tolist()==[127,255]
    assert np.bincount(writes[used],minlength=5).tolist()==[0,32,0,32,0]
    assert not run[writes==2].any()


def test_query_destination_depends_on_bank_size():
    assert M.destination(3,3)=="Frozen base"
    assert M.destination(4,3)=="F specialist"
    assert M.destination(4,4)=="Frozen base"


def test_movie_holds_first_real_key_changes():
    a = SimpleNamespace(name="Arrival",run=np.zeros(6000,int),immediate=np.zeros(6000,bool))
    a.immediate[[3,54,80]] = True
    assert M.events(a)[1]=={54}
    b = SimpleNamespace(name="Return",run=np.zeros(48000,int),promoted=np.zeros(48000,bool),
                        writes=np.full((2,48000),4,np.uint8))
    b.promoted[[940,972,6780]] = True
    b.writes[1,[940,972,6780]] = [1,1,3]
    assert M.events(b)[1]=={940,6780}
    assert 6780 in M.events(b)[0]
