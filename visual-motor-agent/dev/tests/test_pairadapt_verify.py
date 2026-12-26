"""Mutation checks for the independent task 466 verifier."""
import numpy as np
import pytest

import pair_stream
import pairadapt
import pairadapt_verify as audit


WALLS = sum(1 << i for i in (2, 8, 14, 33, 34, 35))


def stream():
    # Up into the border, missed click, right toward the goal, right into the divider.
    states = np.array([[c, 4, WALLS] for c in (0, 0, 0, 1, 1)], np.int64)
    return dict(before=states[:-1], after=states[1:].copy(), actions=np.array([0, 4, 3, 3], np.int8),
                explore=np.array([True, True, False, True]), hit=np.zeros(4, bool),
                lights=audit.check.lights(4, 42))


def test_off_teacher_decisions_and_held_masks():
    data = stream()
    assert audit.events(data, set()) == dict(mazes=1, distinct_walls=1, shortest=[10, 10], hits=0,
                                            exploration=3, changed_command=3, blocked=2, wall=1, miss=1)
    with pytest.raises(ValueError, match="Reserved"):
        audit.events(data, {WALLS})
    data["explore"][-1] = False
    with pytest.raises(ValueError, match="teacher"):
        audit.events(data, set())


def test_invalid_move_through_obstacle_rejected():
    data = stream()
    data["after"][-1, 0] = 2
    with pytest.raises(ValueError, match="cursor"):
        audit.events(data, set())


def test_every_valid_start_in_both_alignments():
    data = stream()
    film = pair_stream.render(data)
    assert audit.film_hash(data) == audit.check.digest(film)
    expected = np.stack([film[j:j+4] for j in range(5)])
    np.testing.assert_array_equal(audit.clips(data, np.arange(5)), expected)
    with pytest.raises(ValueError, match="Incomplete"):
        audit.clips(data, np.array([5]))


def test_result_on_hit_uses_new_goal_and_walls_without_changing_command():
    data = stream()
    data["before"] = np.array([[4, 4, WALLS], [4, 0, WALLS ^ 3 << 27]])
    data["after"] = data["before"][[1, 1]]
    data.update(actions=np.array([4, 4], np.int8), lights=data["lights"][:2])
    frames = audit.clips(data, np.array([0]))
    np.testing.assert_array_equal(frames[0, 0, :16], frames[0, 1, :16])
    np.testing.assert_array_equal(audit.maze.decode(frames)[0], data["before"][[0, 1, 1, 1]])


def test_schedule_checks_decision_phase_and_sigma():
    plan = pairadapt.plan()
    index, sigma = audit.schedule(plan)
    assert index.shape == sigma.shape == (6, 48)
    for name, error in (("index", "phases"), ("sigma", "noise scales")):
        plan[name][2, 30] ^= 1
        with pytest.raises(ValueError, match=error):
            audit.schedule(plan)
        plan[name][2, 30] ^= 1
    plan["index"][0, 0] += 2
    with pytest.raises(ValueError, match="decision"):
        audit.schedule(plan)
