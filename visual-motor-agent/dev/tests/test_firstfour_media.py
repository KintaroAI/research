from types import SimpleNamespace

import numpy as np
import pytest

import firstfour_media as M


def test_find_next_same_specialist():
    v = dict(start=32, end=128, world="D")
    vs = [v, dict(start=128, world="G"), dict(start=256, world="D"), dict(start=640, world="D")]
    assert M.next_entry(vs, v) == 256


def test_measure_own_confirmed_score_and_live_exit_not_joint_score():
    rows = {(t, m): dict(pct=dict(D=a, DG=99)) for t, m, a in
            [(0, M.SAVED, 80), (96, M.LIVE, 82), (96, M.SAVED, 83), (456, M.SAVED, 84)]}
    np.testing.assert_array_equal(M.readings(rows, dict(world="D", start=0, end=96), 456),
                                  [80, 82, 83, 84])


def test_delta_compares_changes_even_when_starting_levels_differ():
    points = np.array([[[91, 79, 91, 91], [80, 88, 81, 81]],
                       [[80, 78, 82, 82], [84, 92, 83, 83]]])
    gain, difference = M.changes(points)
    np.testing.assert_array_equal(gain, [[0, 1], [2, -1]])
    np.testing.assert_array_equal(difference, [2, -2])


def test_count_requires_retention_before_the_exit():
    v = [dict(world=w, length=96, writer=i, retained=4, retained_by_exit=4 if i else 0)
         for i, w in enumerate(M.S.VISIT)]
    v.append(dict(world="A", length=96, writer=None))
    assert M.count(SimpleNamespace(visits=v), 96) == 4
    with pytest.raises(ValueError):
        M.short_visits(v[1:], 96)


def test_saved_marks_follow_real_time_and_ignore_previous_writer():
    r = SimpleNamespace(writes=np.array([1, 1, 3, 3, 3, 3]), saved=np.array([1, 1, 1, 1, 0, 0], bool))
    v = dict(start=1, writer=3, first_confirmation=5, retained_by_exit=2)
    active, saved = M.marked_updates(r, v, 4)
    np.testing.assert_array_equal(active, [False, True, True, True])
    assert not saved.any()
    _, saved = M.marked_updates(r, v, 5)
    np.testing.assert_array_equal(saved, [False, True, True, False, False])
    v["retained_by_exit"] = 1
    with pytest.raises(ValueError):
        M.marked_updates(r, v, 5)
