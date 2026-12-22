"""Task 00298. Challenge reconstruction, time transport, routes and thresholds."""
import numpy as np
import pytest

import alignment_check as audit


def test_extension_needs_two_complete_matching_holds():
    starts = ([9, 16, 23], [14, 18, 22], [7, 14, 21], [6, 13, 20],
              [16, 23], [8, 16, 23], [17, 20, 23], [])
    clips = np.zeros((len(starts), 24, 2, 2), np.uint8)
    for row, changes in zip(clips, starts):
        for change in changes:
            row[change:, -1, -1] += 1
    assert audit.repeats(clips).tolist() == [3, 2, 1, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        audit.repeats(clips[:, :-1])


def test_synthetic_predictions_consume_original_deadlines():
    x = np.tile(np.arange(24), (4, 1))
    k = np.arange(4, dtype=np.uint8)
    shifted = audit.extend(x, k)
    assert shifted[:, 0].tolist() == [0, 1, 2, 3]
    assert shifted[3, -5:].tolist() == [22, 23, 23, 23, 23]
    result = audit.restore(x[:, -1], np.tile(np.arange(1, 9), (4, 1)), k)
    assert result[:, 6].tolist() == [7, 6, 5, 4]
    assert result[:, 7].tolist() == [8, 7, 6, 5]
    assert result[3].tolist() == [23, 23, 23, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        audit.extend(x, k + 1)


def test_continuous_opening_every_age_and_future_invariance():
    clips, targets = audit.continuous([0, 1, 0])
    np.testing.assert_array_equal(clips[:, :, 0], audit.cross.letters("A")[0][:, :4])
    np.testing.assert_array_equal(clips[:, :, :-1, 7:], clips[:, :, 1:, :-7])
    np.testing.assert_array_equal(targets[:, :-1], clips[0, :, 1:, -1])
    changed, different = audit.continuous([0, 0, 0])
    np.testing.assert_array_equal(changed[:, :, :2], clips[:, :, :2])
    assert not np.array_equal(different[:, 1], targets[:, 1])


def test_routing_keeps_ties_and_waits_for_the_next_observation():
    costs = np.array([[[100, 1], [20, 20], [0, 1], [10, 0]]])
    assert audit.follow([0], costs).tolist() == [[0, 1, 1, 0]]
    costs[:, -1] = [0, 50]
    assert audit.follow([0], costs).tolist() == [[0, 1, 1, 0]]


def test_byte_tolerance_applies_to_each_frame_separately():
    images = np.zeros((4, 64, 64), np.uint8)
    copy = images.copy()
    copy[0, 31, 31] = 1
    audit.near_frames(images, copy)
    copy[0] = 1
    with pytest.raises(ValueError):
        audit.near_frames(images, copy)


def test_advance_checks_each_integer_boundary():
    def score(joint, food, errors):
        return dict(joint=dict(by_age=joint), Discs=dict(food=dict(hits=food)),
                    Stream=dict(misses=errors))

    def passes(first=573, other=114, food=20, misses=999):
        return audit.advance([score([0]+[1907]*6, 1000, 1000),
                              score([first, 1907-other]+[1907]*5, 1000+food, misses)])
    assert passes()
    assert not passes(first=572)
    assert not passes(other=115)
    assert not passes(food=21)
    assert not passes(food=-21)
    assert not passes(misses=1000)
