"""Task 00381. Independently enforce source intervals and inherited clocks."""
from functools import partial

import numpy as np
import pytest

import firstfour_check as A


def run(n, slot=1):
    return np.full(n, slot, np.uint8)


def test_no_early_replacement_and_full_trailing_guard():
    first = A.ledger(np.r_[run(35), run(1, 5)], 5, join=0)
    assert first["confirmed"][1] is None
    assert (first["status"][:35] == A.C.H.DISCARDED).all()
    confirmed = A.ledger(run(36), 5, join=0)
    assert confirmed["confirmed"][1] == 4 and confirmed["pending"] == 36
    assert np.array_equal(confirmed["when"], [36]*4 + [0]*32)
    assert confirmed["pending_width"] == 32
    assert A.ledger(run(35), 5, join=0)["pending_width"] == 4


def test_long_run_promotes_regular_blocks_after_first():
    w = run(100)
    plan = A.ledger(w, 5, join=0)
    assert plan["tick"].tolist() == [4, 36, 68, 100]
    assert plan["when"].tolist() == [36]*4 + [68]*32 + [100]*32 + [0]*32
    assert plan["confirmed"][1] == 68 and plan["pending"] == 100
    assert plan["slot"].tolist() == [1]*4


def test_g_continuation_commits_inherited_history_at_seven_only():
    w = np.r_[run(455, 4), run(1, 5), run(36, 4)]
    partial_g = partial(A.ledger, n=5, join=441)
    np.testing.assert_array_equal(partial_g(w[:441])["status"], A.C.H.ledger(w[:441], 5)["status"])
    assert partial_g(w[:447])["confirmed"][4] == 384
    assert partial_g(w[:448])["confirmed"][4] == 416
    plan = partial_g(w)
    assert (plan["when"][384:416] == 448).all()
    assert (plan["status"][416:455] == A.C.H.DISCARDED).all()
    assert plan["when"][456:460].tolist() == [492]*4


def test_clocks_follow_confirmation_and_rate_stays_latched():
    w = np.r_[run(7, 4), run(68), run(1, 5), run(7)]
    logs, rates, points = A.C.timeline(w, 1, (0, 7, 42, 43, 75, 83), first_block=4)
    assert np.flatnonzero(logs["evicted"] < 5).tolist() == [42]
    assert points[7]["slow"][4] == points[42]["slow"][4] == 5024
    assert points[43]["slow"][1] == 4 and points[75]["slow"][1] == 36
    assert points[83]["slow"][1] == 36 and points[83]["live"][1] == 43
    assert rates[7:75].all() and not rates[75:].any()


def test_invalid_join_and_wrong_pending_width_rejected(tmp_path):
    with pytest.raises(ValueError):
        A.ledger(run(8), 5, join=9)
    v, m = np.ones(8, np.float32), np.ones((2, 8), np.float32)
    path = tmp_path/"pending.npz"
    np.savez(path, values=v, moments=m, step=np.int64(4), active=1, run=10, cold_rate=True)
    info = dict(active=1, run=10, cold_rate=True, slow=np.zeros(5, int))
    hashes = {4:A.C.H.digest(v, m, 4)}
    A.C.S.pending(path, 8, info, 4, hashes, block=4)
    with pytest.raises(ValueError):
        A.C.S.pending(path, 8, info, 4, hashes, block=32)
