"""Task 00363. Verify admission on block agreement and distinction from acquisition."""
import numpy as np

import cohere_check as C


def bank():
    return dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
                counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 64, 64, 64]], np.int64),
                mapping=np.array([[3, 0, 1, 2]], np.uint8), chosen=np.ones(31, np.uint8))


def test_failed_block_does_not_reuse_observations_or_create_a_key():
    samples = np.eye(6)[[4, 5]*16+[5]*33]
    flags = np.ones(len(samples), bool)
    r, tests = C.route(samples, flags, bank(), (0, 32, 63, 64, 65))
    assert len(tests) == 2 and [t["last"] for t in tests] == [32, 64]
    assert tests[0]["rejected"] and np.isclose(tests[0]["agreement"], np.sqrt(.5))
    assert not tests[1]["rejected"] and tests[1]["agreement"] == tests[1]["required"]
    assert r["held"].sum() == 63 and r["requests"].sum() == 64
    np.testing.assert_array_equal(r["counts"][:, 4], [0, 0, 0, 1, 2])
    np.testing.assert_array_equal(r["writes"], np.r_[np.full(63, 4), 3, 3])


def test_partial_block_clears_on_ordinary_match():
    samples = np.eye(6)[[4]*31+[0]+[5]*32]
    flags = np.ones(len(samples), bool)
    flags[31] = False
    r, tests = C.route(samples, flags, bank(), (0, 31, 32, 64))
    assert len(tests) == 1 and tests[0]["first"] == 33 and tests[0]["last"] == 64
    np.testing.assert_array_equal(np.flatnonzero(r["agreement"] >= 0), [63])


def test_only_last_observation_selects_the_comparison_parent():
    b = bank()
    x = np.eye(6)[[3]*31+[2]]
    j, agreement, required = C.test_block(x, b["sums"][0], b["counts"][0], b["high"][0])
    assert j == 2 and agreement < required == 1


def test_correct_final_answers_do_not_rescue_early_allocation_or_wrong_retention():
    c = dict(mixed=dict(committed=0), decoy=dict(committed=0),
             pure=dict(confirmed=[0, 0, 0, 32], wrong_committed=0))
    assert C.decision(c, 257, True, True)["advance"]
    assert not C.decision(c, 256, True, True)["advance"]
    c["mixed"]["committed"] = 1
    assert not C.decision(c, 257, True, True)["advance"]
    c["mixed"]["committed"] = 0
    c["pure"]["confirmed"][3] = 0
    assert C.decision(c, 257, True, True)["protection_only"]
