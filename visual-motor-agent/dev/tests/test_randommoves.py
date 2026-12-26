"""Intervention timing, command censoring, and comparison on overlapping trials."""
import numpy as np
import pytest

from eight import actions
import livemaze as live
from paired_check import readout
from randommoves import schedule
from randommoves_scores import common, exposures


def test_uniform_schedule_is_immutable_and_only_affects_suffix():
    directions = schedule()
    np.testing.assert_array_equal(directions, schedule())
    assert (directions[:12000] == -1).all()
    assert set(directions) == {-1, 0, 1, 2, 3}
    assert np.flatnonzero(directions >= 0)[0] == 12004
    assert ((directions.reshape(5, 12000) >= 0).sum(1) == [0, 600, 600, 600, 600]).all()


def test_injected_move_drives_the_query_and_consequence():
    plan = live.schedule(set(), 4)
    n = 23
    forced = np.full(n, -1, np.int8)
    forced[16] = 3
    # The policy proposes Click, which misses unless at the target.
    seen, saved = [], []
    proposal = live.maze.frame(plan['starts'][0], 4, plan['lights'][0, 0])

    def predict(history):
        seen.append(history[-1].copy())
        return proposal

    data = live.play(plan, predict, lambda t, x, y: saved.append(y), count=n, forced=forced)
    assert actions(data['policy'][16]) == 4 and data['actions'][16] == 3
    assert actions(seen[33]) == actions(seen[34]) == 3
    np.testing.assert_array_equal(seen[33], live.maze.frame(data['before'][16], 3, plan['lights'][0, 16]))
    np.testing.assert_array_equal(seen[34], live.maze.frame(data['actual'][16], 3, plan['lights'][0, 16]))
    masks = np.stack(saved)
    np.testing.assert_array_equal(masks, readout(forced >= 0, data['hit'] | data['timeout']))
    assert not masks[4, 0].any() and masks[4, 1, 0]


def test_forced_at_timeout_can_leave_both_windows_empty():
    selected = np.zeros(17, bool)
    selected[12] = True
    assert not live.labels(selected, selected).any()
    masks = live.labels(np.zeros(17, bool), selected)
    assert not masks[0].any() and masks[1].all()


def test_matured_outcomes_exclude_resets_and_the_unfinished_tail():
    n, start = 32, 20
    injected = np.full(n, -1, np.int8)
    injected[[20, 21, 29]] = 3
    a = np.full(n, 3, np.int8)
    a[21] = 1
    timeout = np.arange(n) == 21
    states = np.tile([0, 2, 2], (n, 1))
    data = dict(actions=np.maximum(a, injected), before=states, actual=states,
                hit=np.zeros(n, bool), timeout=timeout)
    valid = readout(injected >= 0, timeout)[start-16:]
    report = exposures(data, injected, a, valid, start, n)
    selected = report['random']
    assert selected['n'] == selected['wall'] == 3
    assert selected['reset'] == selected['pending'] == selected['wall_targets'] == 1
    assert report['different']['n'] == 1 and report['teacher_only'] == 1
    valid[4, 0, 0] = True
    with pytest.raises(ValueError):
        exposures(data, injected, a, valid, start, n)


def test_count_remaining_steps_of_open_maze_and_only_completed_pairs():
    def games(lengths, hits):
        return dict(durations=np.array(lengths), solved=np.array(hits, bool), shortest=np.array(hits, bool))
    a = games([9, 12, 13, 15], [1, 1, 0, 1])
    b = games([9, 14, 20], [1, 0, 1])
    row = common(a, b, begin=14, stop=42)
    assert row['count'] == 1 and row['first_game'] == row['last_game'] == 2
    assert row['decisions'] == [7, 9] and row['solved']['lost'] == 1
    row = common(a, b, begin=14, stop=43)
    assert row['count'] == 2 and row['solved']['gain'] == 1
