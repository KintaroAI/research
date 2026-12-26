"""Check independent transition, contact and path counts for task 488."""
import numpy as np
import pytest

import navlatent_verify as check


def test_training_split_excludes_duplicate_walls_even_with_different_goals():
    sample = np.array([[0, 5, 64]], np.int64)
    check.disjoint(sample, np.array([[0, 5, 8]], np.int64))
    with pytest.raises(ValueError, match='Open layout'):
        check.disjoint(sample, np.array([[3, 4, 64]], np.int64))
    with pytest.raises(ValueError, match='Repeated training'):
        check.disjoint(np.repeat(sample, 2, axis=0), sample)


def test_distinguish_stationary_walls_from_outer_edges():
    states = np.array([[0, 7, 2]], np.int64)
    predicted = np.repeat(states[:, None], 4, axis=1)
    predicted[0, 3, 0] = 6
    report = check.one_step(states, predicted)
    assert report['moved'] == dict(n=1, correct=0, copy=0)
    assert report['wall'] == dict(n=1, correct=0, copy=1)
    assert report['edge'] == dict(n=2, correct=2, copy=2)
    assert report['all'] == dict(n=4, correct=2, copy=3)


def test_returning_to_start_does_not_erase_previous_errors():
    starts = np.array([[0, 7, 2], [0, 7, 2]], np.int64)
    commands = np.array([[1, 0, 1, 0], [3, 3, 3, 3]], np.int8)
    teacher = check.roll(starts, commands)
    predicted = np.repeat(starts[:, None], 4, axis=1)
    report = check.script_counts(starts, commands, predicted, teacher)
    assert report['1'] == dict(last=1, intact=1, teacher=2, copy=1)
    assert report['4'] == dict(last=2, intact=1, teacher=2, copy=1)
    with pytest.raises(ValueError, match='directions'):
        check.roll(starts, np.full((2, 4), 4))


def test_rebuild_compact_index_and_reject_corrupt_transition():
    starts = np.array([[0, 7, 2]], np.int64)
    ids, states, d = check.positions(starts)
    transitions, _ = check.neighbors(states, ids)
    data = dict(starts=starts, states=states, maze=ids, next=transitions, truth=d.astype(np.int64))
    check.check_states(data, starts)
    transitions[0, 1] = 0
    with pytest.raises(ValueError, match='action targets'):
        check.check_states(data, starts)
