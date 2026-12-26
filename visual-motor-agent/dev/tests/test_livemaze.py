"""Task 478. Control the two queries and observe their real supervision exactly."""
import numpy as np

import livemaze as lm
import mazecursor as maze
import paired_check


def test_schedule_matches_by_maze_and_round_light():
    sample = lm.schedule(set(), 8)
    longer = lm.schedule(set(), 10)
    for key in sample:
        np.testing.assert_array_equal(sample[key], longer[key][:8])
    starts = sample['starts']
    np.testing.assert_array_equal(starts[:-1, 1], starts[1:, 0])
    assert all(8 <= maze.distances(g, m)[c] <= 20 for c, g, m in starts)
    replaced = lm.schedule({int(starts[0, 2])}, 8)
    assert starts[0, 2] not in replaced['starts'][:, 2]


def test_timeout_and_success_priority():
    old = (0, 4, 1 << 1)
    new = (4, 9, 16 << 1)
    assert lm.transition(old, 3, 30, new) == (old, old, False, False)
    assert lm.transition(old, 4, 31, new) == (old, new, False, True)
    assert lm.transition(old, 1, 31, new) == ((6, 4, 2), new, False, True)
    assert lm.transition((4, 4, 2), 4, 31, new) == ((4, 4, 2), new, True, False)


def test_online_targets_stop_at_unknown_results():
    for where in range(17):
        event = np.arange(17) == where
        targets = lm.labels(event)
        expected = paired_check.readout(np.zeros(17, bool), event)[0]
        np.testing.assert_array_equal(targets, expected)
        assert targets[0, 0]
    np.testing.assert_array_equal(lm.labels(np.arange(17) == 12).sum(-1), [1, 0])
    assert lm.labels(np.arange(17) == 16).all()


def test_play_observes_actual_pairs_before_update_across_replacements():
    starts = np.array([[0, 1, 0], [1, 35, 2**2], [35, 0, 2**6]])
    lamps = lm.strip.lights(3*32, 123)[:, 0].reshape(3, 32, 8, 8)
    histories, windows = [], []
    actions = [3, 4]+[4]*33

    def predict(history):
        k = len(histories)
        histories.append(history.copy())
        # Wrong board in both forecasts. Neither is copied to the history.
        return maze.frame((34, 33, 0), 0 if k % 2 else actions[k//2], lamps[0, 0])

    def update(t, frames, targets):
        assert len(histories) == 2*t
        windows.append((t, frames.copy(), targets.copy()))

    data = lm.play(dict(starts=starts, lights=lamps), predict, update, len(actions))
    np.testing.assert_array_equal(data['actions'], actions)
    assert data['hit'].sum() == data['timeout'].sum() == 1
    assert data['timeout'][33] and data['hit'][1] and data['game'][-1] == 2
    assert data['actual'][33, 0] == 1 and data['after'][33, 0] == 35
    film = [maze.frame(starts[0])]*24
    for i, a in enumerate(actions):
        for j, field in enumerate(('before', 'after')):
            np.testing.assert_array_equal(histories[i*2+j], film[-24:])
            film.append(maze.frame(data[field][i], a, lamps[data['game'][i], data['step'][i]]))
    assert len(windows) == len(actions)-16
    for tick, frames, targets in windows:
        np.testing.assert_array_equal(frames, film[tick*2-10:tick*2+23])
    assert windows[-1][-1].sum(1).tolist() == [7, 6]


def test_partial_maze_is_not_a_click_or_timeout():
    import livemaze_scores as scores
    import livemaze_verify as check

    plan = lm.schedule(set(), 4)

    def miss(history):
        return maze.frame((1, 2, 0), 4, plan['lights'][0, 0])

    data = lm.play(plan, miss, count=34)
    film, _ = check.reconstruct(plan, data)
    assert film.shape[0] == 24+2*34
    totals, games = scores.results(data, scores.distances(plan['starts']))
    assert totals['complete'] == totals['timeouts'] == 1
    assert totals['unfinished_steps'] == 2 and totals['misses'] == 34
    assert totals['repeated'] == 32 and totals['scored'] == 33
    assert not games['solved'][0] and games['durations'][0] == 32


def test_pairing_uses_completed_common_prefix_only():
    from livemaze_scores import paired_games

    left = dict(solved=np.array([True, False, True]), shortest=np.array([False, False, True]),
                durations=np.array([16, 32, 10]))
    right = dict(solved=np.array([False, True]), shortest=np.array([False, True]),
                 durations=np.array([32, 12]))
    result = paired_games(left, right)
    assert result['games'] == 2 and result['decisions'] == [48, 44]
    assert result['solved'] == dict(gain=1, lost=1, both=0, neither=0)
    assert result['shortest'] == dict(gain=1, lost=0, both=0, neither=1)


def test_two_points_applies_to_each_skill_and_allows_gains():
    from livemaze_scores import retained

    changes = {k: dict(gain=0, lost=5, both=260, neither=23) for k in ('solved', 'shortest')}
    changes['wall'] = dict(gain=1, lost=8, both=340, neither=38)
    assert retained(changes)
    changes['solved'].update(lost=6, both=259)
    assert not retained(changes)
    changes['solved'].update(lost=2, both=263)
    changes['wall'].update(lost=9, both=339)
    assert not retained(changes)


def test_action_run_includes_its_first_decision_and_records_ties():
    from livemaze_media import streak

    data = dict(policy=np.zeros((4, 64, 64), np.uint8), actions=np.array([1, 0, 0, 0]),
                hit=np.zeros(4, bool))
    data['policy'][0, 4, 18] = 5
    data['policy'][2:, 4, 8] = 4
    stats = streak(data)
    assert stats == dict(first_in_run=2, final_action='Up', length=3, min_margin=0, ties=1, last_hit=0)
