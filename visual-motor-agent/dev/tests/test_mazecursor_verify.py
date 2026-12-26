"""Counterexamples for the independent CPU maze checks."""
import hashlib

import numpy as np
import pytest

import mazecursor as world
import mazecursor_eval as scoring
import mazecursor_verify as audit


WALLS = sum(1 << i for i in (2, 8, 14, 33, 34, 35))


def test_padded_distances_handle_alternatives_borders_and_disconnected_cells():
    starts = np.array([[0, 4, WALLS], [1, 4, WALLS], [5, 6, 0], [0, 4, (1 << 1) | (1 << 6)]])
    d = audit.distances(starts)
    assert d[np.arange(4), starts[:, 0]].tolist() == [10, 9, 6, audit.INF]
    assert d[0, 35] == audit.INF
    assert audit.teacher(starts[:2], d, np.arange(2)).tolist() == [3, 1]
    with pytest.raises(ValueError, match="Unreachable"):
        audit.teacher(starts, d, np.arange(4))
    with pytest.raises(ValueError, match="detour"):
        audit.lengths(np.array([[0, 35, 0]]))
    with pytest.raises(ValueError, match="Illegal"):
        audit.distances(np.array([[0, 35, WALLS]]))
    with pytest.raises(ValueError, match="Illegal"):
        audit.distances(np.array([[0, 35, 1 << 36]]))


def test_exactly_one_wall_contact_per_ten_completed_mazes():
    ids = np.arange(24)
    faults = np.isin(ids, [3, 18, 22])
    audit.schedule(ids, faults, 22)
    for changes in ([3], [11], [21], [0]):
        with pytest.raises(ValueError):
            audit.schedule(ids, faults ^ np.isin(ids, changes), 22)
    with pytest.raises(ValueError, match="Multiple"):
        audit.schedule(np.r_[ids, 22], np.r_[faults, True], 22)


def trace():
    # Old goal already reached. The new board opens on a click.
    states = np.array([[0, 0, 1 << 35], [0, 4, WALLS], [1, 4, WALLS],
                       [1, 4, WALLS], [7, 4, WALLS]])
    return dict(before=states[:-1].copy(), after=states[1:].copy(), actions=np.array([4, 3, 3, 1], np.int8),
                failed=np.arange(4) == 2, hit=np.arange(4) == 0, lights=audit.check.lights(4, 46302, 4))


def test_unchanged_board_has_to_be_a_wall_command_and_recover_optimally():
    data = trace()
    last = (0, 0, 35)
    assert audit.demonstrations(data, last, []).tolist() == [10]
    with pytest.raises(ValueError, match="Held-out"):
        audit.demonstrations(data, last, [WALLS])
    data["actions"][2] = 0  # Stopped by top edge instead, same picture.
    with pytest.raises(ValueError, match="wall contacts"):
        audit.demonstrations(data, last, [])
    data = trace()
    data["actions"][3] = 2
    data["after"][3, 0] = 0  # Legal but one step farther.
    with pytest.raises(ValueError, match="shortest"):
        audit.demonstrations(data, last, [])


def test_video_includes_previous_31_frames_with_real_feedback_at_contact():
    data = trace()
    tail = np.arange(31*64*64, dtype=np.uint8).reshape(31, 64, 64)
    tail[:, 0, 0] = np.arange(31)
    expected = np.concatenate((tail, world.render(data)))
    assert audit.film_hash(tail, data) == hashlib.sha256(expected).hexdigest()
    for i in range(4):
        np.testing.assert_array_equal(audit.window(tail, data, audit.START+i+1), expected[i:i+32])
    frames = expected[31:].reshape(1, 4, 64, 64)
    np.testing.assert_array_equal(audit.decode(frames)[0], data["after"])
    np.testing.assert_array_equal(frames[0, 1, 16:], frames[0, 2, 16:])
    assert not np.array_equal(frames[0, 1], frames[0, 2])


def test_curriculum_counts_pending_windows_and_allows_the_eighth_command_to_click():
    old = np.zeros(12, bool)
    old[7] = True
    starts = np.tile([0, 4, WALLS], (15, 1))
    stream = dict(after=starts, hit=np.isin(np.arange(15), [2, 13]), failed=np.arange(15) == 10)
    counts = audit.curriculum(stream, np.array([9, 9]), old)
    assert counts["previous"] == dict(windows=5, uninterrupted=0, commands=1)
    # Only windows ending at offsets 10, 11 and 12 are entirely clear.
    assert counts["added"] == dict(windows=15, uninterrupted=3, commands=4)


def test_shortest_proposal_can_disagree_with_the_reference_at_the_first_move():
    starts = np.array([[0, 4, WALLS]])
    d = audit.distances(starts)
    teacher = np.array([[3, 1, 1, 1, 3, 3, 3, 0]], np.int8)
    alternative = np.array([[1, 1, 1, 3, 3, 3, 3, 0]], np.int8)
    future, _ = audit.path(starts, teacher, d)
    proposed, _ = audit.path(starts, alternative, d)
    pixels = audit.render(proposed[0], alternative[0], audit.check.lights(8, 17))[None]
    probes = dict(starts=starts, teacher=teacher, future=future)
    flags = audit.horizon_flags(probes, d, pixels)
    assert flags["route_prefix"].all()
    assert not flags["joint_prefix"].any()
    assert not flags["teacher_prefix"].any()
    assert flags["exact"][0, -1]
    saved = scoring.opening(starts, pixels)
    audit.horizon_flags(probes, d, pixels, saved)
    saved["optimal"][0, 1] = False
    with pytest.raises(ValueError, match="optimal"):
        audit.horizon_flags(probes, d, pixels, saved)


def test_feedback_counts_false_click_and_wall_contact_until_success():
    starts = np.array([[0, 4, WALLS]])
    d = audit.distances(starts)
    history = np.tile(world.frame(starts[0]), (1, 24, 1, 1))
    probes = dict(starts=starts, lights=audit.check.lights(32, 19)[None],
                  history=history, recovery=history)
    actions = iter([4, 3, 3, 1, 1, 1, 3, 3, 3, 0, 0, 0, 4, 0])

    def predict(past):
        command = next(actions)
        frame = world.frame(starts[0], command, np.full((8, 8), 200, np.uint8))
        return np.tile(frame, (1, 8, 1, 1))

    rows = scoring.rollout(probes, predict)
    summary = audit.totals(audit.live(probes, d, rows), slice(None))
    assert summary == dict(clicks=1, reached=1, shortest=0, excess=2, decisions=13, stalls=2,
                           stalled=1, blocked=1, misses=1, optimal=11, start_distance=10,
                           end_distance=0, reduction=10)
    rows["history_sha256"] = np.array("0"*64)
    with pytest.raises(ValueError, match="history_sha256"):
        audit.live(probes, d, rows)
    rows["live"][0, 13, 0, 0] = 1
    with pytest.raises(ValueError, match="after click"):
        audit.live(probes, d, rows)


def test_repeating_a_failed_move_and_falsely_clicking_do_not_earn_recovery_credit():
    scenes = np.tile([1, 4, WALLS], (3, 1))
    lights = audit.check.lights(3, 11)
    wrong = audit.render(scenes, np.full(3, 3), lights)
    probes = dict(recovery_starts=scenes, recovery=wrong[:, None])
    pixels = audit.render(scenes, np.array([3, 4, 1]), lights)
    counts = audit.recovery(probes, audit.distances(scenes), np.repeat(pixels[:, None], 8, axis=1))
    assert audit.totals(counts, slice(None)) == dict(optimal=1, teacher=1, moved=1,
                                                     repeat=1, blocked=1, misses=1)
