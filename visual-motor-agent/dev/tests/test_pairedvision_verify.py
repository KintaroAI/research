"""Check the two temporal placements and independent board count in task 465."""
import numpy as np

import paired
import pairedvision_verify as audit


WALLS = sum(1 << i for i in (2, 8, 14, 33, 34, 35))


def setup_branches():
    starts = np.array([[0, 4, WALLS]])
    lamps = audit.check.lights(5, 23)[None]
    raw, tail, states = audit.outcomes(starts, lamps)
    original, _, _ = paired.branches(dict(starts=starts, lights=lamps))
    np.testing.assert_array_equal(raw, original[:, :, :8])
    np.testing.assert_array_equal(tail, original[:, :, 8])
    return raw, tail, states


def test_interventions_and_repeated_motion_have_matching_lights_and_distinct_boards():
    raw, _, states = setup_branches()
    np.testing.assert_array_equal(raw[:, :, ::2, :16], raw[:, :, 1::2, :16])
    assert states[0, :, 1, 0].tolist() == [0, 6, 0, 1, 0]
    assert states[0, :, 2, 0].tolist() == [0, 12, 0, 1, 0]
    summary, _, _ = audit.readings(raw, raw)
    assert summary == dict(command=40, board=40, clip=5, first=5, all_five=1,
                           by_command=[1]*5, command_frame=5, result_frame=5, repeat=5,
                           moved=[2, 2], blocked=[2, 2], miss=[1, 1])


def test_one_missing_cursor_rejects_the_pair_and_the_all_five_test():
    raw, _, _ = setup_branches()
    predicted = raw.copy()
    predicted[0, 3, 1, 17:24, 17:24] = 37  # Right moved the cursor to cell one.
    summary, _, _ = audit.readings(raw, predicted)
    assert summary["command"] == 40 and summary["board"] == 39
    assert summary["first"] == 4 and summary["all_five"] == 0
    assert summary["by_command"] == [1, 1, 1, 0, 1]
    assert summary["moved"] == [1, 2] and summary["repeat"] == 5
    assert audit.issues(raw, predicted) == dict(missing=1, duplicate=0, tied=0,
                                               misplaced=0, goal_errors=0, wall_errors=0)


def test_extra_cursor_wrong_wall_and_wrong_light_are_separate_errors():
    raw, _, _ = setup_branches()
    predicted = raw.copy()
    predicted[0, 0, 0, 17:24, 17:24] = predicted[0, 0, 0, 17:24, 9:16]
    predicted[0, 1, 1, 17:24, 25:32] = 37
    predicted[0, 4, 3, :16] = raw[0, 1, 3, :16]
    counts, _, _ = audit.readings(raw, predicted)
    assert (counts["board"], counts["command"], counts["clip"]) == (38, 39, 2)
    assert counts["first"] == 3 and counts["repeat"] == 4
    assert audit.issues(raw, predicted) == dict(missing=0, duplicate=1, tied=0,
                                               misplaced=0, goal_errors=0, wall_errors=1)


def test_shifted_groups_end_at_command_and_preserve_the_extra_frame():
    raw, tail, _ = setup_branches()
    history = np.full((1, 24, 64, 64), 12, np.uint8)
    shifted, keep = audit.aligned_input(history, raw, tail, True)
    assert shifted.shape == (1, 5, 12, 64, 64)
    assert (shifted[:, :, :3] == 12).all()
    np.testing.assert_array_equal(shifted[:, :, keep], raw)
    np.testing.assert_array_equal(shifted[:, :, -1], tail)
    np.testing.assert_array_equal(shifted[:, :, 3], raw[:, :, 0])
    plain, crop = audit.aligned_input(history, raw, tail, False)
    np.testing.assert_array_equal(plain[:, :, crop], raw)


def test_click_command_has_one_pattern_across_two_different_layouts():
    scenes = np.array([[[0, 0, 1 << 1], [0, 4, WALLS]]])
    pair = audit.images(scenes, np.array([[4]], np.int8), audit.check.lights(1, 55)[None])
    np.testing.assert_array_equal(pair[:, 0, :16], pair[:, 1, :16])
    np.testing.assert_array_equal(audit.maze.decode(pair), scenes)


def test_threshold_is_inclusive_and_must_hold_for_each_alignment():
    counts = dict(aligned=dict(first=100), shifted=dict(first=98))
    assert not audit.passed(counts, 20)
    counts["shifted"]["first"] += 1
    assert audit.passed(counts, 20)
