"""Task 00375. Chronological exposures, account of contamination and release timing."""
import numpy as np

import recover_check as R


def test_order_is_bijective_and_resumes_on_the_next_unused_frame():
    seq = R.order()
    assert seq.dtype == np.int64 and len(seq) == 10096
    np.testing.assert_array_equal(np.sort(seq), np.arange(10096))
    np.testing.assert_array_equal(seq[4096:], np.arange(4096, 10096))
    assert (np.diff(seq[:4096].reshape(-1, 8), axis=1) == 1).all()


def block(end, isolated=True, rejected=True):
    return dict(first=end-31, last=end, isolated=isolated, smooth=True,
                strict=False, rejected=rejected)


def test_pure_trigger_needs_63_ordered_frames_and_pair_needs_95():
    for delay, pure, pair in ((62, False, False), (63, True, False), (94, True, False), (95, True, True)):
        t = R.JOIN+delay
        tests = [block(t-32), block(t, rejected=False)]
        result = R.opportunities(tests, np.ones(t, bool))
        assert result["pure_release"] == pure
        assert result["both_ordered"] == pair


def test_single_block_mistake_is_counted_without_allocating():
    tests = [block(43), block(75, isolated=False)]
    result = R.opportunities(tests, np.ones(75, bool))
    assert result["early_single"] == [43] and result["shuffled_single"] == 1
    assert not result["pure_release"] and result["rejected"] == 2


def test_seam_is_mixed_and_temporary_weight_update_leaves_a_key():
    n = R.JOIN+160
    events = np.arange(n) == R.JOIN+95
    old = np.arange(n) <= 10
    w = np.where(old, 2, np.where(events.cumsum(), 0, 3)).astype(np.uint8)
    raw = np.where(old, 3, np.where(events.cumsum(), 1, 255)).astype(np.uint8)
    result = R.access(dict(writes=w, chosen=raw, cede=events), np.full(20, 3, np.uint8))
    assert result["transition"]["total"] == result["incoming"]["total"] == 31
    assert result["incoming"]["old_keys"] == [0, 0, 0, 11]
    assert result["incoming"]["discarded"] == 11 and result["incoming"]["committed"] == 0
    assert result["ordered"]["retained"] == [32, 0, 0]
    assert result["ordered"]["live"] == 33 and result["total"]["unsafe"] == 0


def test_correct_ending_is_distinct_from_timely_recovery():
    good = dict(passed=True)
    access = dict(total=dict(unsafe=0), ordered=dict(retained=[100, 0, 0]))
    decide = lambda d: R.verdict(R.JOIN+d, dict(pure_release=True), access, good, good)
    assert decide(500)["advance"]
    assert decide(501)["learned"] and not decide(501)["timely"]
    assert not decide(501)["advance"]
    access["total"]["unsafe"] = 1
    assert not decide(500)["safe"]
