"""Task 00370. Indexing at the seam, source order and hypothetical retention."""
import numpy as np
import pytest

import scramble_check as S


def test_pixels_use_signed_differences_and_the_preceding_observation():
    frames = np.zeros((31+32, 1, 2), np.uint8)
    frames[30, 0, :] = 255
    frames[-1, 0, 0] = 128
    change = S.changes(frames)
    np.testing.assert_array_equal(change, [255]+30*[0]+[64])
    values = S.error_stats(np.tile([2., .25], (32, 1)), change)
    assert values["change"] == 319/32 and values["internal_change"] == 64/31
    assert values["pixel"] == .25 and values["latent"] == 2.


def test_count_forward_and_reverse_source_neighbors():
    assert S.neighbors(np.array([0, 1, 4, 3, 2])) == dict(forward=1, reverse=2, adjacent=3)
    order = np.random.default_rng(370).permutation(S.N)
    assert S.neighbors(order) == dict(forward=2, reverse=0, adjacent=2)


def test_proposed_writes_distinguish_incoming_and_current_blocks():
    before = np.full(54, 2, np.uint8)
    writes = np.array([2]*11+[3]*63+[0]*99, np.uint8)
    r = S.opportunities({"writes": writes}, before)
    assert r["inherited"] == dict(committed=32, discarded=22, live=0)
    assert r["mixed"]["proposed"] == r["mixed"]["discarded"] == 11
    assert r["writes"] == [99, 0, 11, 63] and r["proposed"] == 110
    assert r["pure"]["confirmed"] == [64, 0, 0] and r["live"] == 35


def test_trigger_metrics_stop_at_the_last_decision_frame():
    frames = np.zeros((31+90, 1, 1), np.uint8)
    frames[31+75:] = 255
    losses = np.full((90, 2), .25)
    losses[75:] = .9
    held = np.zeros(len(losses), bool)
    events = held.copy()
    events[74] = True
    record = dict(chosen=np.full(90, S.Q.REFUSE, np.uint8), writes=np.full(90, 3, np.uint8),
                  held=held, requests=held, rescued=held, cede=events, rejected=held)
    tests = [dict(first=12, last=43), dict(first=44, last=75)]
    r = S.summarize(frames, np.arange(90), losses, held, record, tests, np.array([2], np.uint8))
    assert r["tests"][0]["mixed"] == 20 and r["tests"][1]["mixed"] == 0
    assert r["tests"][1]["pixel"] == .25 and r["tests"][1]["change"] == 0.
    assert r["pixel"] > .25 and r["change"] > 0.


@pytest.mark.parametrize("ordered,random,expected", [(75, None, True), (75, 75, False),
                                                      (75, 4096, False), (None, None, False),
                                                      (76, None, False)])
def test_pass_requires_expected_timing_and_complete_rejection(ordered, random, expected):
    assert S.passed({"Ordered": dict(cede=ordered), "Random": dict(cede=random)}) == expected
