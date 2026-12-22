import numpy as np

from probation_run import provisional,committed,false_recovery


def test_early_request_leaves_memory_unchanged_and_slot_available():
    keys = np.eye(3)[[0,1,1,0,2,2,2,2]]
    flags = np.zeros(len(keys),bool)
    dest,request,held,sums,n,hi,abandoned = provisional(keys,flags,3)
    assert dest.tolist()==[0,1,1,0,1,1,1,1]
    assert committed(request,held,dest)==[38,44,-1]
    assert abandoned==2 and held.sum()==4
    np.testing.assert_array_equal(sums,[[2,0,0],[0,0,2],[0,0,0]])
    assert n.tolist()==[2,2,0] and not hi.any()


def test_count_can_survive_change_of_mark_and_unfinished_run():
    keys = np.eye(3)[[0,1,1,1,2,2]]
    flags = np.array([False,True,True,False,True,True])
    dest,request,held,sums,n,hi,abandoned = provisional(keys,flags,3)
    assert dest.tolist()==[0,1,1,1,2,2]
    assert n.tolist()==[1,1,0] and hi.sum()==0
    assert committed(request,held,dest)==[38,41,-1]
    assert abandoned==2


def test_early_success_can_fail_at_pure_examples():
    labels = np.repeat([2,0,1],[50,60,30])
    choices = labels[37:].copy()
    choices[50+31-37:110-37] = 2
    info = dict(lags=[0,0],mapping=[0,1,2])
    assert false_recovery(labels,choices,info)==1
    choices[50+31-37] = 0
    assert false_recovery(labels,choices,info)==0
