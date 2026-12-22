"""Task 00351. Verify request streaks, continuity, replacement and decisions."""
import numpy as np

import cede_check as C


def initial():
    return dict(sums=np.eye(6, dtype=np.float32)[None, :4], counts=np.ones((1, 4), np.int64),
                high=np.array([[0, 0, 1, 1]], np.int64), mapping=np.array([[0, 0, 1, 2]], np.uint8),
                chosen=np.full(31, 3, np.uint8))


def run(sequence, flags, arm="Cede"):
    return C.route(np.eye(6)[sequence], np.array(flags, bool), initial(), 2, arm, (0, len(flags)))


def test_preserve_incoming_streak_then_release_and_freeze_familiar_key():
    ids = [3]*11+[4]*35+[0]*40
    flags = [True]*46+[False]*40
    control = run(ids, flags, "Full")
    assert C.release(control) is None and not control["requests"].any()
    np.testing.assert_array_equal(control["writes"][:11], [2]*11)
    r = run(ids, flags)
    assert C.release(r) == 43 and r["requests"].sum() == 32 and r["held"].sum() == 31
    np.testing.assert_array_equal(r["writes"][:11], [2]*11)
    np.testing.assert_array_equal(r["writes"][11:42], [3]*31)
    np.testing.assert_array_equal(r["writes"][42:46], [0]*4)
    assert (r["writes"][46:] == 3).all() and (r["chosen"][46:] == 0).all()
    np.testing.assert_array_equal(r["mapping"][-1], [3, 0, 1, 2])
    np.testing.assert_array_equal(r["counts"][-1], [2, 4, 1, 12])
    np.testing.assert_array_equal(r["sums"][-1, 0], [1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(r["sums"][-1, 1], [0, 0, 0, 0, 4, 0])


def test_request_interrupted_by_familiar_history():
    ids = [4]*31+[0]+[4]*32
    r = run(ids, [True]*31+[False]+[True]*32)
    assert C.release(r) == 64 and r["held"].sum() == 62 and r["writes"][-1] == 0


def test_only_dedicated_idle_low_pair_eligible():
    old = initial()
    mapping, counts, high = (old[k][0] for k in ("mapping", "counts", "high"))
    assert C.available(mapping, counts, high, 2)
    assert not C.available(mapping, counts, high, 0)
    mapping[2] = 0
    assert not C.available(mapping, counts, high, 2)
    mapping[2], high[0] = 1, 1
    assert not C.available(mapping, counts, high, 2)


def test_handoff_keeps_tail_unless_interrupted_and_reset_forgets_old_slot_clock():
    prior = np.repeat([0, 3, 2], [64, 1, 944]).astype(np.uint8)
    live = np.r_[prior, np.full(11, 2, np.uint8)]
    plan, slow, clock = C.clocks(live, 100, None)
    assert plan["run"] == 955 and slow[2] == 996 and clock[2] == 1055
    after = np.r_[live, np.full(31, 3, np.uint8), np.zeros(64, np.uint8)]
    plan, slow, clock = C.clocks(after, 100, len(live)+32)
    np.testing.assert_array_equal(slow, [132, 100, 996])
    np.testing.assert_array_equal(clock, [164, 100, 996])
    assert (plan["status"][len(prior):len(live)] == C.H.DISCARDED).all()


def test_specialist_under_cutoff_moves_to_reference_after_transfer():
    data = run([4]*32, [True]*32)
    queries = np.array([[0, 0, .4, 0, 0, .9165], [0, 0, 1, 0, 0, 0]])
    C.lookup(data, dict.fromkeys(C.WORLDS, queries))
    for w in C.WORLDS:
        np.testing.assert_array_equal(data[w+"_route"], [[0, 1], [3, 1]])


def test_floor_gate_and_ball_claim_separate():
    ticks = C.C.SAVES
    state = dict.fromkeys(ticks, (np.zeros((3, 2)), None, np.zeros(3, int)))
    record = dict(writes=np.full(48000, 3, np.uint8), chosen=np.full(48000, 255, np.uint8),
                  requests=np.zeros(48000, bool), held=np.zeros(48000, bool), cede=np.zeros(48000, bool))
    record["cede"][42] = True
    for paddle in (39, 40):
        rows = {str(t): dict(Key=dict(pct=dict(joint=60., D=80., E=80., Discs=45., A=80., poison=55.),
                                      ball=dict(n=100, hits=3 if t else 0),
                                      paddle=dict(n=100, hits=paddle if t==6000 else 70)),
                             Copy=dict(ball=dict(n=100, hits=2))) for t in ticks}
        r = C.summarize(rows, record, state, np.array([3], np.uint8), ticks)
        assert r["proceed"] == (paddle == 40)
        assert r["advance"] and not r["full"] and len(r["ball_failed"]) == 7
