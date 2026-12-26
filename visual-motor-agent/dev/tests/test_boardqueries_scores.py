"""Separate newly scheduled queries from originals and compare the right live prefixes."""
import numpy as np
import pytest

import boardqueries_scores as scores
import mazecursor as maze


def test_split_queries_follow_their_ticks_and_score_their_own_boards(monkeypatch):
    # From cell 0, Right hits the wall in cell 1, Up is an edge and Down reaches cell 6.
    original = np.array([-1, -1, -1, 3, 0, -1, 1, -1], np.int8)
    both = np.array([-1, -1, 1, 3, 0, 3, 1, 0], np.int8)
    monkeypatch.setattr(scores, 'START', 2)
    monkeypatch.setattr(scores, 'TICKS', (4, 6, 8))
    monkeypatch.setattr(scores.simulator, 'schedule', lambda: original)
    monkeypatch.setattr(scores.simulator, 'double_schedule', lambda: both)
    data = dict(before=np.tile([0, 7, 2], (8, 1)), actions=np.array([0, 0, 1, 3, 1, 1, 3, 0]),
                hit=np.zeros(8, bool), timeout=np.arange(8) == 7)

    def observations(schedule):
        i = np.flatnonzero(schedule >= 0)
        after = data['before'][i]
        after[:, 0] = np.where(schedule[i] == 1, 6, 0)
        forecast = np.stack([maze.frame(state) for state in after])
        forecast[i == 5] = maze.frame((6, 7, 2))  # Incorrect prediction on one additional wall.
        return dict(direction=schedule, ticks=i+1, before=data['before'][i],
                    after=after, forecast=forecast)

    baseline = scores.query_counts(data, observations(original))
    assert set(baseline) == {'total', 'alternatives', 'periods'}
    report = scores.query_counts(data, observations(both), doubled=True)
    assert report['original'] == baseline['total']
    assert report['original']['duplicate_wall'] == report['original']['wall_correct'] == 1
    assert report['extra'] == dict(n=3, wall=1, wall_correct=0, edge=1, moved=1, moved_correct=1,
                                   correct=2, live_click=0, live_reset=1, duplicate=2, duplicate_wall=0)
    assert report['alternatives']['n'] == 3
    assert [block['correct'] for block in report['periods']] == [2, 1, 2]
    with pytest.raises(ValueError, match='query schedule'):
        scores.query_counts(data, observations(both))
    both[3] = 2  # Even an erroneous generator cannot silently replace a retained case.
    with pytest.raises(ValueError, match='retained query directions'):
        scores.query_counts(data, observations(both), doubled=True)


@pytest.mark.parametrize('arm,field,limit', [
    ('greedy', 'actions', 2), ('random', 'actions', 1), ('random', 'policy', 2),
    ('copy', 'outcome', 4), ('copy', 'after', 4),
])
def test_query_takes_effect_only_after_current_live_decision(monkeypatch, arm, field, limit):
    standard = np.array([-1, 0, -1, -1, -1], np.int8)
    monkeypatch.setattr(scores.simulator, 'schedule', lambda: standard)
    direction = np.array([-1, 0, -1, 1, -1], np.int8)
    old = {name: np.zeros(5) for name in ('before', 'actions', 'after', 'policy', 'outcome')}
    data = {**old, field: np.zeros(5)}
    data[field][limit:] = 1
    scores.check_prefix(data, old, direction, arm)
    data[field][limit-1] = 1
    with pytest.raises(ValueError, match='common live prefix'):
        scores.check_prefix(data, old, direction, arm)
