import numpy as np

import shortstay_media as M


def test_eight_are_not_counted_twice_at_step_64():
    lengths = (7,8,31,32,33,63,64,95,96)
    assert [M.retained(k,True) for k in lengths]==[0,0,0,8,8,8,32,32,64]
    assert [M.retained(k,False) for k in lengths]==[0,0,0,0,0,0,32,32,64]


def test_incoming_run_is_unchanged_but_next_run_confirms():
    prefix = np.ones(15,int)
    w = np.repeat([1,4,0,4,2],[19,1,32,1,31])
    np.testing.assert_array_equal(np.flatnonzero(M.confirmed(prefix,w,True)),np.arange(20,28))
    assert not M.confirmed(prefix,w,False).any()


def test_replay_existing_full_schedule_without_using_world_labels():
    prefix = np.array([4,4])
    w = np.repeat([0,1,2,4,3],[50,49,51,2,48])
    assert M.confirmed(prefix,w,True).sum()==32
    assert M.confirmed(prefix,w,False).sum()==0
