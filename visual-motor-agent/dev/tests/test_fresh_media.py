"""Task 00347. Distinguish planned writes, new allocations and the base fallback."""
from types import SimpleNamespace

import numpy as np
import pytest

import fresh_media as M


def table():
    keys = np.full(160,M.REFUSED,np.uint8)
    writes = np.full(160,3,np.uint8)
    held = np.zeros(160,bool)
    for i in (31,94):
        held[i:i+31] = True
    requests = held.copy()
    requests[[62,125]] = True
    keys[62:94] = 0
    keys[125:] = 1
    writes[keys<4] = 0
    mapping = np.array([[255]*4,[0,0,255,255]],np.uint8)
    return keys,writes,requests,held,mapping,(0,160)


def test_two_keys_can_create_a_single_destination_and_write_on_commit():
    keys,writes,requests,held,mapping,ticks = table()
    first,slots = M.allocations(keys,writes,requests,held,mapping,ticks)
    np.testing.assert_equal(first,[63,126,-1,-1])
    np.testing.assert_equal(slots[keys==255],255)
    np.testing.assert_equal(slots[keys<4],0)
    run = SimpleNamespace(keys=keys,held=held,requests=requests,book=M.B.ledger(writes,3))
    assert [M.status(run,t) for t in (31,32,62,63,64)]==["Collecting","Request held","Request held","New key","Updating"]


def test_loaded_retrieval_without_updates_is_distinct_from_being_unallocated():
    keys,writes,requests,held,mapping,ticks = table()
    mapping[:,2] = 1
    keys[32:36] = 2
    held[32:36] = requests[32:36] = False
    with pytest.raises(ValueError):
        M.allocations(keys,writes,requests,held,mapping,ticks)
    keys[:94] = 255
    keys[31:62] = 2
    held[:94] = requests[:94] = False
    mapping[:,0] = 0
    writes[:94] = 3
    first,slots = M.allocations(keys,writes,requests,held,mapping,ticks)
    np.testing.assert_equal(first,[0,126,0,-1])
    assert slots[31]==1 and writes[31]==3


def test_missing_first_write_and_phantom_early_activation_rejected():
    args = table()
    args[1][62] = 3
    with pytest.raises(ValueError):
        M.allocations(*args)
    args = table()
    args[0][93] = 1
    with pytest.raises(ValueError):
        M.allocations(*args)
    args = table()
    args[4][1,2] = 1
    with pytest.raises(ValueError):
        M.allocations(*args)


def test_coverage_excludes_prefix_and_counts_source_windows_not_commit_world():
    labels = np.repeat([0,1],100)
    writes = np.full(200,3)
    writes[31:159] = 0
    counts = M.coverage(labels,M.B.ledger(writes,3))
    np.testing.assert_equal(counts[0],[69,28,0,0,31])
    np.testing.assert_equal(counts[1],[69,0,0,0,27])
    np.testing.assert_equal(counts[2],[0,28,0,0,4])


def test_prerecording_is_unused_even_during_short_screen(tmp_path):
    np.savez(tmp_path/"stream.npz",labels=np.arange(100))
    np.save(tmp_path/"frames.npy",np.arange(131))
    frames,labels = M.recording(tmp_path,42)
    np.testing.assert_equal(frames,np.arange(31,73))
    np.testing.assert_equal(labels,np.arange(42))


def test_movie_keeps_first_read_and_every_allocation_within_runtime(monkeypatch):
    first = np.array([63,1053,2032,3043])
    data = SimpleNamespace(ticks=M.R.SAVES,runs=[SimpleNamespace(first=np.zeros(4,int)),SimpleNamespace(first=first)])
    for name in ("diagnostic","forecast","event"):
        monkeypatch.setattr(M,name,lambda d,t,s=name:(s,t))
    for name in ("opening","trajectory"):
        monkeypatch.setattr(M,name,lambda d,s=name:s)
    frames,holds = zip(*M.scenes(data))
    assert ("forecast",0) in frames and ("diagnostic",48000) in frames
    assert all(("event",t) in frames for t in first)
    assert sum(holds)<=55*M.FPS
