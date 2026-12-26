"""Task 485. Test full-branch rejection, matched changes and target claim timing."""
import numpy as np
import pytest

import midream_scores as scores


def test_filter_removes_earlier_correct_walls_as_well_as_wrong_ones():
    start = np.array([[0, 7, 2]])
    actions = np.array([[0, 3, 3, 1], [1, 3, 0, 1], [2, 2, 2, 2], [3, 1, 3, 2]], np.int8)
    actual, types = scores.replay(start, actions)
    assert types['wall'][:, 0].tolist() == [False, False, False, True]
    assert types['edge'][:, 0].tolist() == [True, False, True, False]
    older = actual.copy()
    older[3, 3, 1] = -1  # Earlier correct wall is lost at step four.
    older[0, 1, 0] = -2  # First incorrect wall is filtered immediately.
    models, paired = scores.compare(start, actions, np.array([1]), {'12k': older, '60k': actual})
    changes = models['12k']['alternative']['horizon']
    assert changes['1']['first']['wall']['correct'] == 1
    assert changes['4']['first']['wall']['lost'] == 1
    assert changes['4']['all']['wall'] == dict(n=3, kept=0, exact=2, lost=2, correct=0,
                                               filtered_wrong=1, wrong_kept=0)
    assert changes['4']['n'] == 3 and changes['4']['kept'] == 1
    assert models['12k']['same']['horizon']['4']['correct'] == 1
    assert paired['alternative']['4']['kept'] == dict(both=1, gained=2, lost=0, neither=0)


def test_only_first_apparent_target_claim_matters_and_missed_includes_rejected():
    actual = np.zeros((5, 4, 3), int)
    actual[:, :, 1] = 1
    actual[:3, 1:3, 0] = 1
    dream = actual.copy()
    dream[0, 0, 0] = 1   # Early false claim. A later correct claim cannot undo it.
    dream[1, 1, 0] = 0   # Late claim during a true second step on target.
    dream[2, 1:3, :2] = -1
    dream[3, 2, 0] = 1
    dream[3, 3, 0] = -1  # Later unreadable image discards the whole branch.
    dream[4, 1, :2] = -2  # Two missing labels cannot indicate success.
    _, paths = scores.flags(actual, dream)
    result = scores.arrivals(actual, dream, paths['kept'][:, -1], np.ones(5, bool))
    assert result['kept'] == dict(n=2, actual=2, claimed=2, true=1, false=1, missed=1, exact_time=0)
    assert result['rejected'] == dict(n=3, actual=1, claimed=1, true=0, false=1, missed=1, exact_time=0)
    assert result['all']['actual']-result['kept']['true'] == 2


def test_right_final_board_cannot_restore_an_incorrect_but_readable_prefix():
    actual = np.tile([2, 0, 1], (1, 4, 1))
    decoded = actual.copy()
    decoded[0, 1, 0] = 0
    local, paths = scores.flags(actual, decoded)
    assert local.tolist() == [[True, False, True, True]]
    assert paths['wrong_kept'].tolist() == [[False, True, True, True]]


def test_all_screen_thresholds_are_inclusive_and_require_claims():
    full = dict(n=40, kept=20, correct=19)
    arrivals = dict(claimed=20, true=19)
    assert scores.screen(full, arrivals)
    assert not scores.screen(dict(full, n=41), arrivals)
    assert not scores.screen(dict(full, correct=18), arrivals)
    assert not scores.screen(full, dict(claimed=0, true=0))
    assert not scores.screen(full, dict(arrivals, true=18))


def test_reject_incomplete_branch_schedules():
    with pytest.raises(ValueError, match='UDLR'):
        scores.replay(np.array([[6, 12, 1]]), np.zeros((4, 4), np.int8))
