"""Check solver comparisons, fractional vote changes and terminal-inclusive error."""
import numpy as np
import pytest
import torch

import navvalue_verify as audit


def test_categorical_expected_moves_is_not_argmax():
    logits = torch.full((3, 36), -500.)
    logits[0, 35] = 500.
    logits[1, :] = 0.
    logits[2, [0, 6]] = 0.
    np.testing.assert_allclose(audit.expected_moves(logits), [35., 17.5, 3.])
    logits[0, 3] = float("nan")
    with pytest.raises(ValueError, match="36 finite"):
        audit.expected_moves(logits)


def test_fractional_changes_exclude_nonchoices_and_hold_equal_credit():
    # At cell zero, Manhattan has tied minima with one of two directions optimal.
    index = np.array([[1, 2, 3, 0], [0, 1, 1, 1], [0, 2, 2, 2], [0, 3, 3, 3]])
    legal = index != np.arange(4)[:, None]
    distance = np.array([5, 4, 6, 4])
    grid = np.array([3, 2, 2, 4])

    def result(x):
        return audit.paired(index, legal, distance, grid, np.array(x))

    assert result([0, 1, 1, 1]) == dict(better=1, worse=0, same=0)
    assert result([0, 2, 1, 1]) == dict(better=0, worse=0, same=1)
    assert result([0, 2, 1, 3]) == dict(better=0, worse=1, same=0)


def test_terminal_included_in_mae_excluded_from_rank_and_votes():
    starts = np.array([[0, 3, (1 << 2) | (1 << 7)]], np.int64)
    ids, states, distance = audit.geometry.positions(starts)
    codes = np.stack([distance, np.ones(len(ids))], axis=1)
    predicted = distance.astype(np.float32)
    predicted[distance == 0] = 7
    data = audit.evaluate(starts, ids, states, np.array([0, 2, 4]), codes, predicted)
    assert data["mae"]["value"] == pytest.approx(7/len(ids))
    assert data["mae"]["mean"] == pytest.approx(abs(distance-2).mean())
    assert data["spearman"]["value"] == pytest.approx(1.)
    assert not data["useful"]
    assert sum(data["paired"].values()) == data["groups"]["choice"]["n"]


def test_comparison_detects_corrupt_correlation():
    with pytest.raises(AssertionError):
        audit.compare({"spearman": {"value": .25}}, {"spearman": {"value": .26}})
