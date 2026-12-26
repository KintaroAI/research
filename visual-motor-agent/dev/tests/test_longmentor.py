"""Continuation, block boundaries and original retention thresholds."""
import numpy as np
import pytest

from longmentor import Resume
from longmentor_scores import intervals, retained


def test_rebuild_then_use_live_predictor_on_first_unseen_frame():
    film = np.arange(29)
    old = dict(actions=np.array([1, 0]), policy=np.array([7, 9]), outcome=np.array([8, 10]))
    seen = []
    resume = Resume(old, film[:28], lambda x: seen.append(int(x[0])) or 42)
    assert [resume(film[j:j+24]) for j in range(6)] == [7, 8, 9, 10, 42, 42]
    assert seen == [4, 5]


@pytest.mark.parametrize('at', [0, 1, 2])
def test_wrong_prefix_or_boundary_rejected(at):
    film = np.arange(26)
    old = dict(actions=[0], policy=[7], outcome=[8])
    resume = Resume(old, film, lambda x: 42)
    for j in range(at):
        resume(film[j:j+24])
    with pytest.raises(ValueError, match='history'):
        resume(film[at:at+24]+1)


def test_reporting_period_preserves_cross_boundary_events():
    blocks = [dict(start=1+i, stop=1+i, clicks=i % 2, repeated=i > 0, commands=[i, 1])
              for i in range(4)]
    assert intervals(blocks, 2) == [dict(start=1, stop=2, clicks=1, repeated=1, commands=[1, 2]),
                                    dict(start=3, stop=4, clicks=1, repeated=2, commands=[5, 2])]
    with pytest.raises(ValueError):
        intervals(blocks, 3)


def test_original_retention_gates_are_inclusive():
    def changes(previous, current, n):
        return dict(gain=0, lost=previous-current, both=current, neither=n-previous)
    row = dict(solved=changes(285, 280, 288), shortest=changes(236, 231, 288),
               wall=changes(363, 356, 387))
    assert retained(row)
    for key in row:
        fail = dict(row[key])
        fail['lost'] += 1
        fail['both'] -= 1
        assert not retained({**row, key: fail})
