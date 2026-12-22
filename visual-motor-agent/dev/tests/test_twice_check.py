"""Task 00374. Make sure the bit cannot survive missed requests or a failed test."""
import numpy as np

import twice_check as T


def sample(n):
    bank = dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
                counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 0, 64, 64]], np.int64),
                mapping=np.array([[0, 0, 1, 2]], np.uint8), chosen=np.full(31, 3, np.uint8))
    images = np.arange(31+n, dtype=np.uint8)[:, None, None]
    return images, np.eye(6)[4+np.arange(n)%2], np.ones(n, bool), bank, (0, n)


def test_two_consecutive_blocks_are_necessary_and_sufficient():
    r, tests = T.route(*sample(70))
    assert T.C.release(r) == 64 and [t["last"] for t in tests] == [32, 64]
    np.testing.assert_array_equal(np.flatnonzero(r["armed"]), np.arange(31, 63))
    assert tests[0]["qualifies"] and tests[0]["rejected"] and tests[1]["accepted"]
    assert r["held"].sum() == 63 and r["writes"][63] == 0
    assert T.waiting(r["requests"], tests)[1]["pairs"] == [[32, 64]]


def test_one_missing_request_cancels_evidence_immediately():
    frames, x, flags, old, ticks = sample(104)
    flags[37] = False
    r, tests = T.route(frames, x, flags, old, ticks)
    assert r["armed"][36] and not r["armed"][37] and not r["armed"][68]
    assert [t["last"] for t in tests] == [32, 70, 102]
    runs = T.waiting(r["requests"], tests)[1]
    assert runs["interruptions"] == [38] and runs["pairs"] == [[70, 102]]


def test_failed_continuity_clears_even_if_every_request_is_present():
    frames, x, flags, old, ticks = sample(128)
    frames[31+32:31+64] = 0
    r, tests = T.route(frames, x, flags, old, ticks)
    assert r["armed"][62] and not r["armed"][63]
    assert T.C.release(r) == 128
    runs = T.waiting(r["requests"], tests)[1]
    assert runs["failed"] == [64] and runs["starts"] == [32, 96]


def test_first_qualifying_block_alone_leaves_pending_evidence():
    r, tests = T.route(*sample(63))
    assert T.C.release(r) is None and r["armed"][-1]
    assert T.waiting(r["requests"], tests)[1]["pending"]


def test_strict_consistency_can_release_without_continuity():
    frames, x, flags, old, ticks = sample(32)
    frames[:] = 0
    x[:] = x[0]
    r, tests = T.route(frames, x, flags, old, ticks)
    assert T.C.release(r) == 32 and not r["armed"].any()
    assert tests[0]["strict"] and not tests[0]["smooth"]


def test_ordered_must_release_on_time_while_both_controls_abstain():
    good = dict(Ordered=dict(cede=107, first_difference=75, original_release=75,
                             tests=[dict(mixed=0)]), Random=dict(cede=None), Chunks=dict(cede=None))
    assert T.verdict(good)["advance"]
    good["Ordered"]["cede"] = 501
    assert not T.verdict(good)["advance"]
    good["Ordered"]["cede"] = None
    assert not T.verdict(good)["advance"]
