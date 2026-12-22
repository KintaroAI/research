"""Check exposure windows and direct accounting of the four routing policies."""
import numpy as np
import pytest

import retime_media as M


def test_exposures_keep_last_32_ticks_and_retime_only_the_last_five_pages():
    steps = np.arange(38)//6
    runs = np.array([17,18,24,30,36])
    last,retimed = M.exposures(steps,runs)
    np.testing.assert_array_equal(last,np.arange(6,38))
    np.testing.assert_array_equal(steps[retimed],np.repeat(np.arange(2,7),[6,7,7,7,5]))
    wrong = runs.copy()
    wrong[-1] -= 1
    with pytest.raises(AssertionError):
        M.exposures(steps,wrong)


def test_short_inner_run_and_few_pages_require_the_same_fallback():
    for steps in (np.repeat(np.arange(5),[12,3,9,8,6]),np.arange(38)//10):
        last,retimed = M.exposures(steps,np.full(5,-1))
        np.testing.assert_array_equal(last,retimed)
    steps = np.repeat(np.arange(5),[1,4,25,7,1])
    _,retimed = M.exposures(steps,[0,1,5,30,37])
    assert len(retimed)==32 and retimed[0]==0 and retimed[-1]==37


def test_all_orders_use_their_own_first_a_and_mapping():
    shape = (len(M.CONDITIONS),len(M.ORDERS),len(M.METHODS),3*M.N)
    chosen = np.zeros(shape,np.uint8)
    temp = np.zeros(shape,bool)
    results = []
    for j,order in enumerate(M.ORDERS):
        ids = np.concatenate([M.BLOCKS[k] for k in order])
        mapping = np.roll(np.arange(3),j%3)
        chosen[:,j] = mapping[ids//M.N]
        chosen[:,j,0,ids==1] = mapping[1]
        temp[:,j,1,ids==1] = True
        rows = []
        for k in range(4):
            early = [mapping[0],mapping[1] if not k else mapping[0],mapping[0]]
            rows.append(dict(mapping=mapping,correct=[M.N-int(not k),M.N,M.N],
                             first_a=early,passed=True,abandoned=int(k==1)))
        results.append(rows)
    report = dict(results=[results]*len(M.CONDITIONS),passes={name:[48,126] for name in M.METHODS},
                  errors={name:[0,0] if k else [48,126] for k,name in enumerate(M.METHODS)})
    outcome = M.outcomes(report,chosen,temp)
    assert outcome.errors.sum()==174 and outcome.abandoned.sum()==174
    assert outcome.pending[:,:,1,1].all() and outcome.pending.sum()==174
    assert outcome.temporary.sum()==174
    report["errors"][M.METHODS[0]][1] -= 1
    with pytest.raises(AssertionError):
        M.outcomes(report,chosen,temp)


def test_movie_covers_all_schedules_and_both_paired_changes_under_55s(monkeypatch):
    monkeypatch.setattr(M,"live",lambda data,i:i)
    monkeypatch.setattr(M,"grid",lambda data:"grid")
    monkeypatch.setattr(M,"opening",lambda data:"opening")
    monkeypatch.setattr(M,"overview",lambda data:"overview")
    pages,holds = zip(*M.scenes(None))
    assert pages==(*range(29),"grid","opening","overview")
    assert sum(holds)<55*M.FPS
    assert M.CHANGES==((0,1),(2,3),(0,2),(1,3))
