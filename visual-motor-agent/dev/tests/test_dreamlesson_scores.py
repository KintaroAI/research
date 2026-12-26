"""Task 486. Distinguish useful, redundant and misleading suggestions."""
import numpy as np

from dreamlesson_scores import advice, verdict


def test_advice_handles_equal_shortest_routes_and_uses_arrival_step():
    # From 0 to 7 both Down and Right are shortest choices.
    data = dict(before=np.tile([0, 7, 0], (6, 1)), actions=np.array([0, 1, 3, 1, 3, 2], np.int8))
    actions = np.zeros((5, 4, 4), np.int8)
    actions[:, :, 0] = np.arange(4)
    actions[:, 1, 1] = 3
    actions[:, 3, 1] = 1
    dreams = dict(ticks=np.array([2, 3, 4, 5, 6]), actions=actions,
                  chosen=np.array([1, 1, 0, -1, 3], np.int8),
                  arrival=np.array([2, 2, 1, 0, 3], np.int8))
    result = advice(data, dreams)
    assert result['eligible'] == 5 and result['lessons'] == 4
    assert result['same']['n'] == result['same']['true_optimal'] == 1
    # Last advice would reach 7 at two moves but leave it by the claimed third move.
    assert result['different'] == dict(n=3, true=1, false=2, optimal=2, student_optimal=2,
                                      better=1, worse=1, both=1, neither=0, true_optimal=1)
    assert result['all']['both'] == 2


def test_no_lessons_yields_no_claims():
    record = dict(before=np.array([[7, 8, 0]]), actions=np.array([1], np.int8))
    dreams = dict(ticks=np.array([1]), actions=np.zeros((1, 4, 4), np.int8),
                  chosen=np.array([-1], np.int8), arrival=np.array([0]))
    report = advice(record, dreams)
    assert report['eligible'] == 1 and report['lessons'] == 0
    assert not any(report['all'].values())


def test_verdict_requires_gain_without_solve_or_wall_decline():
    base = dict(solved=284, wall=300, shortest=245)
    gain = dict(base, shortest=248)
    assert verdict(base, gain) == dict(promising=True, near_tie=False)
    assert not verdict(base, dict(gain, wall=299))['promising']
    assert not verdict(base, dict(gain, solved=283))['promising']
    for change in (-3, -2, 0, 2):
        assert verdict(base, dict(base, shortest=245+change)) == dict(promising=False, near_tie=abs(change) < 3)
