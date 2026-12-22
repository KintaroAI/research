"""Task 00333. Match D/E histories, separate selectors and enforce all late criteria."""
import numpy as np
import pytest

import competition_check as C


def test_first_valid_cycle_and_same_terminal_board_for_every_age():
    successor = C.substitution()
    np.testing.assert_array_equal(successor, [9, 15, 1, 11, 2, 12, 0, 8, 14, 3, 6, 4, 7, 10, 13, 5])
    assert (successor != C.X.NEXT).all()
    history, answer = C.questions(successor)
    d, target = C.X.letters("D")[:2]
    np.testing.assert_array_equal(history[:, -1], d.reshape(896, 24, 16)[:, -1])
    assert np.count_nonzero(answer != C.G.IDS[target[:, :, 6]].reshape(896, 16)) == 14336
    for age, x in enumerate(history.reshape(7, 128, 24, 16)):
        np.testing.assert_array_equal(successor[x[:, -2-age]], x[:, -1])
        np.testing.assert_array_equal(successor[x[:, :-7]], x[:, 7:])


def test_suffix_and_visual_can_use_different_views_for_matching_positions():
    d = np.array([[1, 2], [3, 4]])
    e = d+4
    dguess = np.stack((d, e, d.copy()))
    dguess[2, 1, 1] = 0
    eguess = np.stack((d, e, d))
    result, hit = C.answers(dguess, eguess, d, e, np.array([1, 2]), np.array([0, 1]))
    assert result == dict(D=1, E=2, both=1, replacement=2, choice=[1, 1, 0])
    np.testing.assert_array_equal(hit, [[False, False], [True, True]])
    with pytest.raises(ValueError):
        C.answers(dguess, eguess, d, d, np.array([1, 2]), np.array([0, 1]))


def test_longest_counts_both_endpoints_and_isolated_runs():
    assert C.longest(np.zeros(4, bool)) == 0
    assert C.longest(np.ones(8, bool)) == 8
    assert C.longest(np.array([1, 1, 0, 1, 0, 1, 1, 1], bool)) == 3


def test_all_five_floors_and_two_relative_d_scores_bind():
    def row(d=86, forced=86, joint=60, food=45, e=11469, both=8602):
        return dict(auto=dict(joint=joint, D=d, Discs=food), forced=[{}, dict(D=forced), {}],
                    extra=dict(Key=dict(E=e, both=both, replacement=0)))
    rows = {str(t): row() for t in C.SAVES}
    rows["0"] = row(d=88, forced=88, e=1, both=0)
    rows["12000"] = row(d=10)
    assert C.decisions(rows)["advance"]
    failures = [dict(joint=59.99), dict(d=79.99), dict(food=44.99), dict(e=11468),
                dict(both=8601), dict(d=85.99), dict(forced=85.99)]
    for t, args in zip(C.SAVES[-7:], failures, strict=True):
        rows[str(t)] = row(**args)
    verdict = C.decisions(rows)
    assert not verdict["advance"] and verdict["failed"] == list(C.SAVES[-7:])
    assert rows["36000"]["failed"] == ["E"] and rows["40000"]["failed"] == ["DE"]
    assert rows["44000"]["failed"] == ["retained"] and rows["48000"]["failed"] == ["forced"]


def test_repeated_d_slot_requests_wait_until_the_32nd_proposal_at_the_seam():
    prev = np.full(31, 2, np.uint8)
    chosen = np.ones(500, np.uint8)
    actual = C.A.masks(prev, chosen)["Steady"]
    np.testing.assert_array_equal(actual[:31], 3)
    np.testing.assert_array_equal(actual[31:], 1)
    assert C.longest(chosen == 1) == 500
