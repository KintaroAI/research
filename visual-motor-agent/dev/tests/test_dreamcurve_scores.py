"""Task 484. Free-play censoring, imagined click evidence and matched fixed scripts."""
import numpy as np
import pytest

import dreamcurve_scores as scores
import longdream_scores as base


def test_classify_issued_clicks_using_only_the_preceding_board():
    # Matching negative labels are unreadable, even if the simulator accepted a click.
    starts = np.tile([0, 8, 0], (6, 1))
    actions = np.tile([1, 4], (6, 1))
    decoded = np.zeros((6, 2, 3), dtype=np.int64)
    decoded[:, 0, :2] = [[8, 8], [8, 8], [6, 8], [6, 8], [-1, -1], [7, -2]]
    hit = np.array([2, 0, 2, 0, 2, 0])
    rows = dict(actions=actions, hit=hit, decoded=decoded)
    assert scores.clicks(starts, rows) == dict(issued=6, true_positive=1, false_positive=1,
                                              false_negative=1, true_negative=1,
                                              unreadable_hit=1, unreadable_miss=1)


def test_multiple_real_attempts_and_padding():
    starts = np.array([[6, 7, 0]])
    rows = dict(actions=np.array([[4, 3, 4, -1]]), hit=np.array([3]),
                decoded=np.array([[[6, 6, 0], [7, 7, 0], [6, 7, 0], [-1, -1, -1]]]))
    result = scores.clicks(starts, rows)
    assert result['issued'] == 2 and result['true_negative'] == result['true_positive'] == 1


def test_full_cohort_guide_and_successful_early_endings():
    exact = np.ones((10, 8), bool)
    exact[0, 1] = exact[1, 2] = False
    exact[:9, 4:] = False
    rows = dict(exact=exact, scored=np.arange(8)[None, :] < np.array([4]*9+[8])[:, None],
                first_error=np.array([2, 3]+[0]*8), hit=np.array([5]*9+[0]))
    rows['moved'] = rows['scored'].copy()
    h = {str(t): base.horizon(rows, t) for t in (1, 2, 4, 8)}
    assert h['4']['exact'] == 10 and h['4']['prefix'] == 8
    assert h['8']['eligible'] == h['8']['prefix'] == 1
    assert h['8']['finished'] == 9 and h['8']['clean_finishes'] == 7
    assert scores.guide(h, 10) == 2
    assert scores.guide({'4': h['4'], '8': h['8']}, 10) == 0


def test_fixed_gains_losses_require_an_unbroken_prefix_and_identical_script():
    def sample():
        return dict(actions=np.zeros((4, 32), np.int8), after=np.zeros((4, 32, 3), np.int64),
                    scored=np.ones((4, 32), bool), exact=np.ones((4, 32), bool))

    before, after = sample(), sample()
    before['exact'][:2, 1] = False
    after['exact'][1:3, 7] = False
    table = scores.paired(before, after)
    assert table['4'] == dict(both=2, gained=2, lost=0, neither=0)
    assert table['32'] == dict(both=1, gained=1, lost=1, neither=1)
    after['actions'][0, 0] = 1
    with pytest.raises(AssertionError):
        scores.paired(before, after)


def test_comparisons_include_both_role_transitions_and_each_same_tick_pair():
    pairs = list(scores.contrasts())
    assert len(set(pairs)) == len(pairs) == 11
    assert ('Original/0', 'Teacher/12000') in pairs
    assert ('Student/12000', 'Student/60000') in pairs
    for t in scores.TICKS:
        assert (f'Student/{t}', f'Teacher/{t}') in pairs
