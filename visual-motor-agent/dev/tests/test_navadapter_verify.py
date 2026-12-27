"""Task 493. Check the nonzero dim context, command trace and per-board pairing."""
import numpy as np
import pytest

import navadapter_verify as audit


def trace():
    states = np.array([[0, 5, 4], [8, 8, 1 << 20]], np.int64)
    levels = audit.brightness(states)
    w = np.zeros((3, 5, 4, 4), np.float32)
    w[1, 2, 2, 3] = .75
    w[2, 2, 2, 3] = 1.25
    w[2, 3, 3, 2] = 1.25
    matrices = np.eye(4, dtype=np.float32)+(
        w[:, None]*levels.astype(np.float32)[None, :, :, None, None]).sum(2)
    return levels, w, matrices


def test_real_dim_lights_influence_scores_even_when_identity_still_wins():
    levels, w, matrices = trace()
    np.testing.assert_allclose(levels*255, [[48]*5, [48, 48, 225, 225, 48]])
    assert matrices[2, 0, 3, 2] > 0
    choices = audit.decisions(levels, w, matrices, w[-1])
    np.testing.assert_array_equal(choices[2], [[0, 1, 2, 3], [0, 1, 3, 2]])
    np.testing.assert_array_equal(choices[1], choices[0])


def test_checks_every_intermediate_score_even_if_decision_is_unchanged():
    levels, w, matrices = trace()
    matrices[1, 1, 2, 3] += .01
    with pytest.raises(AssertionError):
        audit.decisions(levels, w, matrices, w[-1])


def test_checks_final_checkpoint_and_zero_initialization():
    levels, w, matrices = trace()
    with pytest.raises(ValueError, match='final adapter'):
        audit.decisions(levels, w, matrices, w[1])
    w[0] = .001
    with pytest.raises(ValueError, match='initialization'):
        audit.decisions(levels, w, matrices, w[-1])


def test_mapping_reindexes_commands_for_every_board_and_can_duplicate():
    samples = np.arange(12).reshape(3, 4)
    row = dict(decoded=np.arange(3), samples=samples, predictions=samples[..., None])
    mapped = audit.mapped(row, [0, 0, 3, 2])
    expected = [[0, 0, 3, 2], [4, 4, 7, 6], [8, 8, 11, 10]]
    np.testing.assert_array_equal(mapped['decoded'], row['decoded'])
    np.testing.assert_array_equal(mapped['samples'], expected)
    np.testing.assert_array_equal(mapped['predictions'][..., 0], expected)
