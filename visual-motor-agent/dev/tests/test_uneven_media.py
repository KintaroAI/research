from types import SimpleNamespace

import numpy as np

import uneven_media as M


def test_mixed_boundaries_use_variable_lengths_including_last_partial_visit():
    order = np.array([4,2,5])
    lengths = np.array([64,96,320])
    labels = np.repeat(order,lengths)[:168]
    edges,ids,mixed = M.boundaries(order,lengths,labels)
    np.testing.assert_array_equal(edges,[0,64,160,480])
    assert ids[-1]==2 and mixed.sum()==31+31+8
    assert mixed[64] and mixed[94] and not mixed[95]


def test_interrupted_and_still_pending_cold_runs_differ():
    writes = np.repeat([1,4,3,4,2],[63,1,64,2,9])
    cold = np.isin(np.arange(len(writes)),[0,64,130])
    failed,pending = M.interruptions(writes,cold)
    assert pending and failed.tolist()==[0]


def test_grouping_excludes_fixed_base_and_incomplete_visits_and_wrong_steps():
    order = np.array([4,0,5,3])
    lengths = np.array([96]*4)
    labels = np.repeat(order,lengths)[:-1]
    edges,_,mixed = M.boundaries(order,lengths,labels)
    writes = M.R.TARGET[labels].copy()
    writes[95] = 1
    status = np.where(np.arange(len(labels))<96,M.B.KEPT,M.B.LOST)
    r = SimpleNamespace(writes=writes,status=status,mixed=mixed)
    d = SimpleNamespace(edges=edges,order=order,labels=labels,runs=[r,r])
    assert list(M.grouped(d))==[(96,2,129,64,1)]
