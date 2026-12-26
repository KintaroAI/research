"""A correction later in a dream cannot erase an earlier mistake."""
import numpy as np
from longdream_contacts import compare, events


def test_last_attempt_has_no_following_move_and_stays_excluded():
    x = np.array([[1, 1, 0, 1], [1, 1, 1, 1]], bool)
    events_at = np.array([[1, 3], [1, 3]])
    result = events(x, events_at)
    np.testing.assert_array_equal(result['through'], [[1, 0], [1, 1]])
    np.testing.assert_array_equal(result['next_eligible'], [[1, 0], [1, 0]])
    np.testing.assert_array_equal(result['next_correct'], [[0, 0], [1, 0]])


def test_pair_requires_clean_histories_in_both_models():
    a = np.array([[1, 0], [1, 1], [0, 1], [1, 1], [1, 0]], bool)
    b = np.array([[1, 1], [1, 0], [1, 1], [1, 1], [1, 0]], bool)
    idx = np.ones((5, 1), int)
    result = compare(events(a, idx), events(b, idx))
    assert result == dict(eligible=[4], both=[1], gained=[1], lost=[1], neither=[1])
