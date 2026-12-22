"""Task 00343. Timing, promotion, rollback, digest and decision checks."""
import numpy as np
import pytest

import buffer_check as B


@pytest.mark.parametrize("n,committed,pending", [(1,0,None), (31,0,None), (32,0,32), (63,0,32),
                                                (64,32,64), (95,32,64), (96,64,96)])
def test_second_block_required_and_no_forced_final_commit(n, committed, pending):
    plan = B.ledger(np.zeros(n, np.uint8), 3)
    assert plan["pending"] == pending and plan["active"] == 0 and plan["run"] == n
    assert B.counts(plan["status"]) == dict(committed=committed, discarded=0, live=n-committed)


def test_skip_and_direct_change_both_discard_partial_and_pending_updates():
    writes = np.repeat([1, 0, 3, 1, 3], [66, 50, 3, 31, 1]).astype(np.uint8)
    plan = B.ledger(writes, 3)
    assert plan["active"] == 3 and not plan["run"] and plan["pending"] is None
    assert plan["confirmed"] == [None, 32, None]
    np.testing.assert_array_equal(plan["tick"], [32, 64, 98])
    np.testing.assert_array_equal(plan["slot"], [1, 1, 0])
    assert B.counts(plan["status"]) == dict(committed=32, discarded=115, live=0)


def test_pending_hash_checks_values_both_moments_and_clock(tmp_path):
    plan = B.ledger(np.zeros(33, np.uint8), 3)
    value, moments = np.ones(2, np.float32), np.ones((2, 2), np.float32)
    states = {32: B.digest(value, moments, 132)}
    path = tmp_path/"test.npz"
    def save():
        np.savez(path, active=np.int64(0), run=np.int64(33), values=value, moments=moments, step=np.int64(132))
    save()
    B.pending_state(path, 2, plan, [100, 0, 0], states)
    moments[1, 0] += 1
    save()
    with pytest.raises(AssertionError):
        B.pending_state(path, 2, plan, [100, 0, 0], states)


def test_replay_resumes_at_confirmed_state_and_ignores_terminal_flush(monkeypatch):
    # First run promotes 32, second run starts there and promotes another 64.
    writes = np.repeat([0, 3, 0, 3, 0], [77, 4, 100, 717, 102]).astype(np.uint8)
    movie = np.arange(1031)
    costs = np.zeros((1000, 2), np.float32)
    def state(steps):
        clocks = np.array([steps, 0, 0], np.int64)
        values = clocks.astype(np.float32)[:, None]
        return values, np.repeat(values[:, None], 2, 1), clocks
    def point(x):
        return B.row(state(x), 0)
    visible = {0: state(0), 500: state(96), 1000: state(198)}
    slow = {0: state(0), 500: state(96), 1000: state(160)}
    pending = {0: point(0), 500: point(0), 1000: point(192)}
    ends = {32: 32, 64: 64, 113: 64, 145: 96, 177: 128, 930: 128, 962: 160, 994: 192}
    digests = {t: B.digest(*point(x)) for t, x in ends.items()}
    def update(codec, net, base, ids, start, frames, lr):
        n = len(frames)-31
        if frames[0] in (81, 898):
            assert start[2] == {81: 32, 898: 96}[frames[0]]
        return start[0]+n, start[1]+n, costs[:n]
    monkeypatch.setattr(B.P, "replay", update)
    args = None, None, None, None, state(0), movie, writes, costs, (visible, slow, pending), digests
    B.replay_prefix(*args)
    digests[113] = digests[32]
    with pytest.raises(AssertionError):
        B.replay_prefix(*args)


def test_mixed_updates_reported_separately_from_pure_discarded_and_still_live():
    ticks = B.R.SAVES[:6]
    labels = np.tile(np.repeat(np.arange(4), 1000), 2)[:6000]
    choices = np.full(6000, 255, np.uint8)
    choices[:70] = 1
    choices[-42:] = 1
    writes = np.full(6000, 3, np.uint8)
    writes[choices == 1] = 1
    rows = {str(t): {"Key": {"pct": dict(joint=60., D=80., E=80., Discs=45.)}} for t in ticks}
    visible = dict.fromkeys(ticks, (np.zeros((3, 2)), None, np.zeros(3, int)))
    report = B.summarize(rows, visible, {"chosen": np.tile(choices, 8)}, writes, labels, ticks)
    assert report["committed"] == 32 and report["discarded"] == 38 and report["live"] == 42
    assert report["coverage"]["mixed"]["committed"] == 31
    assert report["coverage"]["A"]["committed"] == 1
    assert report["proceed"] and not report["sustained"]


def test_gate_needs_both_rules_in_one_arm():
    branches = {a: dict(proceed=False, sustained=False) for a in B.R.ARMS}
    assert not B.decision(branches, 6000)["proceed"]
    with pytest.raises(ValueError):
        B.decision(branches, 48000)
    branches["Four"]["proceed"] = True
    assert B.decision(branches, 48000)["proceed"]
