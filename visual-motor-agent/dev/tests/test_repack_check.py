"""Task 00355. Count resident storage and distinguish admission from copying and writes."""
import numpy as np

import repack_check as R


def initial():
    return dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
                counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 64, 64, 64]], np.int64),
                mapping=np.array([[3, 0, 1, 2]], np.uint8), chosen=np.ones(31, np.uint8))


def test_rule_needs_32_consecutive_high_refusals_and_copies_best_compatible_key():
    x = np.zeros((64, 6))
    x[:31, 5] = 1
    x[31, 0] = 1
    x[32:, 4] = 1
    x[-1] = [.6, .1, .4, .2, .4, 0]
    flags = np.ones(64, bool)
    flags[31] = False
    r = R.route(x, flags, initial(), [0, 31, 63, 64])
    assert r["split"].sum() == 1 and r["split"][63] and r["parent"] == 1
    assert r["requests"].sum() == 63 and r["held"].sum() == 62
    assert (r["writes"][:63] == 4).all() and r["writes"][63] == 3
    assert r["counts"][-2, -1] == 0 and r["counts"][-1, -1] == 1
    np.testing.assert_array_equal(r["mapping"][-2], [3, 0, 1, 2, 255])
    np.testing.assert_array_equal(r["mapping"][-1], [4, 0, 1, 2, 3])
    np.testing.assert_allclose(r["sums"][-1, 4], x[-1])


def test_retired_optimizer_never_updates_its_key_or_values():
    x = np.eye(6)[[5]*32+[1]*40+[2]*40]
    x[31, 2] = .3
    result = R.route(x, np.ones(len(x), bool), initial(), [0, 32, len(x)])
    assert result["parent"] == 1
    assert (result["chosen"][32:72] == 1).all() and (result["writes"][32:72] == R.IDLE).all()
    assert (result["writes"][103:] == 1).all()
    assert result["counts"][-1, 1] == 64 and result["counts"][-1, 2] == 104
    R.lookup(result, dict(F=np.eye(6)[[0, 1, 2, 5]]))
    np.testing.assert_array_equal(result["F_route"][0], [3, 0, 1, 3])
    np.testing.assert_array_equal(result["F_route"][-1], [4, 0, 1, 3])


def test_persistent_payload_counts_only_two_optimizer_pairs_after_split():
    old, new = R.budget(3), R.budget(4)
    assert old["arrays"] == 634624 and new["arrays"] == 587776
    assert old["clocks"] == 24 and new["clocks"] == 16
    assert new["values"]-old["values"] == 15808*4
    assert old["moments"]-new["moments"] == 15808*8
    assert new["sums"]-old["sums"] == 4096*4


def test_new_slot_is_logical_fourth_and_second_moment_record():
    data = np.arange(20).reshape(4, 5)
    moments = np.arange(20).reshape(2, 2, 5)
    step = np.array([5, 18])
    v, m, k = R.row((data, moments, step), 3, [1, 3])
    np.testing.assert_array_equal(v, data[3])
    np.testing.assert_array_equal(m, moments[1])
    assert k == 18


def test_commit_attribution_counts_reclaimed_old_tail_separately():
    prior = np.zeros(54, np.uint8)
    applied = np.repeat(np.array([0, 4, 3, 1], np.uint8), [12, 31, 96, 64])
    chosen = np.repeat(np.array([1, 255, 4, 2], np.uint8), [12, 31, 96, 64])
    record = dict(writes=applied, chosen=chosen, rescued=np.zeros(len(applied), bool))
    r = R.coverage(prior, record, len(applied))
    assert r["mixed"]["discarded"] == 12 and r["inherited_tail"]["committed"] == 32
    assert r["pure"]["confirmed"] == [0, 32, 0, 64]
    assert r["pure"]["wrong_committed"] == 32 and r["pure"]["wrong_write"] == 64
