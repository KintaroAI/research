import numpy as np
import pytest

import five_train as B


def scores(total):
    return np.column_stack([total, np.zeros(B.N)]).astype(np.float32)


def test_exact_tie_prefers_stable_index_or_incumbent():
    tie = scores([4, 2, 4, 2, 3])
    assert B.choose(tie, None, .25) == 1
    assert B.choose(tie, 3, 0.) == 1
    assert B.choose(tie, 3, .25) == 3


def test_quarter_is_strict_and_uses_both_terms():
    cost = scores([7, 4, 3, 2, 9])
    cost[3, 1] = 1.5
    assert B.choose(cost, 1, .25) == 1
    cost[3, 1] = .99
    assert B.choose(cost, 1, .25) == 3
    assert B.choose(cost, None, .25) == 3


@pytest.mark.parametrize("bad", [np.nan, -1., np.inf])
def test_reject_invalid_evidence_in_idle_slot(bad):
    loss = scores([0, 1, 2, 3, bad])
    with pytest.raises(ValueError):
        B.choose(loss, 0, .25)


def test_content_store_preserves_same_model_different_clocks(tmp_path):
    w = np.arange(5, dtype=np.float32)
    names = [B.store(tmp_path, w) for _ in range(B.N)]
    assert len(list(tmp_path.glob("*.npy"))) == 1
    np.testing.assert_array_equal(B.load_rows(tmp_path, names, (5,)), np.stack([w]*B.N))
    np.save(tmp_path/(names[-1]+".npy"), -w)
    with pytest.raises(ValueError):
        B.load_rows(tmp_path, names, (5,))


def test_five_schedule_covers_arrival_and_last_absent_scores():
    B.A.check_schedule(B.PLAN)
    assert len(B.PLAN) == 192
    assert B.SAVES[-1] == 96000
    for t in (24000, 48000, 72000, 84000):
        assert t in B.SAVES and t+500 in B.SAVES
