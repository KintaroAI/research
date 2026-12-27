"""Task 494. Distinguish matched intensity from matched location and unchanged training."""
import numpy as np
import pytest

import navequal_verify as audit


def test_brightness_is_paired_per_board_and_locations_are_fixed():
    states = np.array([[2, 5, 0], [13, 13, 1 << 6]], np.int64)
    pair = audit.cues(states)
    levels = audit.brightness(pair)
    np.testing.assert_allclose(levels.sum(1), [594/255]*2)
    np.testing.assert_array_equal((pair[0] != pair[1]).sum((1, 2)), [256, 256])
    np.testing.assert_array_equal(pair[0, :, 12:], pair[1, :, 12:])
    # A change outside the lamp strip also affects total brightness.
    pair[0, 1, 0, 0] ^= 1
    with pytest.raises(ValueError, match='brightness'):
        audit.brightness(pair)


def test_equal_brightness_cannot_hide_a_wrong_lamp():
    pair = audit.cues(np.array([[2, 5, 0]], np.int64))
    pair[0, 0, 4:12, 8:16] = 48
    pair[0, 0, 4:12, 48:56] = 225
    with pytest.raises(ValueError, match='locations'):
        audit.brightness(pair)


def trace():
    levels = np.array([[225, 225, 48, 48, 48], [48, 48, 225, 225, 48]])/255
    terms = np.ones(2000, np.float32)
    weights = np.zeros((2001, 5, 4, 4), np.float32)
    weights[30:, 2, 2, 3] = 2
    weights[35:, 3, 3, 2] = 2
    scores = np.eye(4)+np.einsum('ml,tlij->tmij', levels, weights)
    now = dict(terms=terms, weights=weights, matrices=scores.astype(np.float32))
    old = {key: x.copy() for key, x in now.items()}
    old['matrices'][:, 0, 2, 3] = .1
    return levels, old, now


def test_only_previous_a_scores_are_allowed_to_change():
    levels, old, now = trace()
    choices = audit.training_path(now, old, levels, now['weights'][-1])
    np.testing.assert_array_equal(choices[-1], audit.CORRECT)
    np.testing.assert_array_equal(choices[30, 1], [0, 1, 3, 3])


@pytest.mark.parametrize('field', ['weights', 'terms', 'matrices'])
def test_checks_intermediate_weights_losses_and_b_scores(field):
    levels, old, now = trace()
    old[field][123] += .001
    with pytest.raises(ValueError, match='vm478'):
        audit.training_path(now, old, levels, now['weights'][-1])
