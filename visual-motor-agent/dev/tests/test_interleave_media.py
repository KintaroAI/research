"""Task 00348. Ensure source visits drive coverage even when confirmation comes later."""
from types import SimpleNamespace

import numpy as np
import pytest

import interleave_media as M
from interleave_inputs import schedule


def test_short_visit_retains_a_pure_block_even_if_confirmation_is_in_next_visit():
    labels = np.repeat([3,2],96)
    writes = np.full(len(labels),3)
    writes[62:126] = 1
    v,next_v = M.visits(labels,M.B.ledger(writes,3))
    assert (v.start,v.end,v.duration,v.world)==(1,96,96,3)
    assert (v.by_end,v.kept)==(0,32)
    assert next_v.kept==0


def test_confirmed_mixed_writes_never_register_as_pure():
    labels = np.repeat([0,1],96)
    writes = np.full(len(labels),3)
    writes[95:159] = 2
    a,b = M.visits(labels,M.B.ledger(writes,3))
    assert (a.kept,b.kept)==(1,0)
    run = SimpleNamespace(visits=[a,b])
    assert M.grouped(run)==[(96,2,1,1)]


def fixture(arm,end):
    order,durations = schedule(arm)
    labels = np.repeat(order.ravel(),durations.ravel())[:end]
    book = M.B.ledger(np.full(len(labels),3),3)
    first = np.cumsum(np.r_[0,durations[0,:3]])+63
    return SimpleNamespace(name=arm,first=first,visits=M.visits(labels,book))


@pytest.mark.parametrize("ticks",[M.EARLY,M.SAVES])
def test_schedule_and_movie_include_all_short_visit_frames_and_balance_checkpoint(ticks,monkeypatch):
    runs = [fixture(arm,ticks[-1]) for arm in M.ARMS]
    data = SimpleNamespace(runs=runs,ticks=ticks)
    assert len(M.grouped(runs[0]))==len(M.grouped(runs[1]))==1
    assert len(M.grouped(runs[2]))==4
    for duration,n,missed,kept in M.grouped(runs[2]):
        assert n==missed==ticks[-1]//4000 and kept==0
    short = next(v for v in runs[-1].visits if v.duration==96)
    times = dict(M.timeline(data))
    assert set(range(short.start,short.end+1)).issubset(times)
    assert all(times[t]>1 for run in runs for t in run.first)
    for name in ("event","readers","forecast"):
        monkeypatch.setattr(M,name,lambda d,t,s=name:(s,t))
    for name in ("setup","scores"):
        monkeypatch.setattr(M,name,lambda d,s=name:s)
    pages,holds = zip(*M.scenes(data))
    assert all(("readers",t) in pages for t in (16000,ticks[-1]))
    assert sum(holds)<=55*M.FPS
