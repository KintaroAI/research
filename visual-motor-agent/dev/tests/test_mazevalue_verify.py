"""Task 477. Independent feature, timing, return, tie and validation-split checks."""
import numpy as np
import pytest

import mazevalue as score
import mazevalue_verify as audit


def test_features_precommand_click_stops_and_return_to_origin():
    start = np.array([[7, 9, 0]])
    actions = np.array([[[3, 3, 4, 4], [4, 2, 3, 2], [2, 3, 0, 1], [4, 4, 2, 1], [1, 0, 1, 4]]])
    cursor = np.array([[[8, 9, 15, 9], [7, 6, 7, 6], [7, -1, 1, 7], [-1, 9, 9, 10], [13, 7, 13, 8]]])
    goals = np.full_like(cursor, 9)
    goals[0, 3, 0] = -1
    measures = audit.features(start, actions, cursor, goals).reshape(5, 4, 7)
    assert np.flatnonzero(measures[0, 0]).tolist() == [5]
    assert np.flatnonzero(measures[0, 1]).tolist() == [5, 6]
    assert np.flatnonzero(measures[0, 2]).tolist() == [0]
    assert not measures[0, 3].any()
    assert measures[1].argmax(1).tolist() == [1, 5, 4, 4]
    assert measures[2].argmax(1).tolist() == [3, 2, 2, 4]
    assert measures[3].argmax(1).tolist() == [1, 1, 3, 5]
    assert measures[4].argmax(1).tolist() == [5, 4, 4, 1]


def test_penalized_fit_uses_only_training_set_and_within_start_differences():
    rng = np.random.default_rng(477)
    x = rng.integers(2, size=(17, 5, 28)).astype(float)
    y = rng.random((17, 5))
    w = audit.fit(x, y, 12)
    x[12:] = 0.
    y[12:] = 100.
    np.testing.assert_allclose(w, audit.fit(x, y, 12))
    np.testing.assert_allclose(w, audit.fit(x+7, y-4, 12))
    features = audit.center(x[:12]).reshape(-1, 28)
    labels = audit.center(y[:12]).ravel()
    np.testing.assert_allclose(features.T @ (labels-features @ w), w, atol=1e-11)
    values = audit.predict_values(x, w)
    assert values.dtype == np.float32
    np.testing.assert_allclose(values.sum(-1), 0, atol=2e-7)


def test_labels_are_zero_for_timeout_and_include_first_move():
    origin = np.array([[0, 0, 0]], dtype=np.int64)
    commands = np.array([[[0, 4, -1], [1, 0, 4], [2, 4, -1], [3, 4, 4], [4, -1, -1]]], dtype=np.int8)
    hits = np.array([[2, 3, 2, 0, 1]], np.int16)
    np.testing.assert_allclose(audit.returns(origin, commands, hits), [[.95, .95**2, .95, 0., 1.]])
    hits[0, 3] = 2
    with pytest.raises(ValueError, match="successful clicks"):
        audit.returns(origin, commands, hits)


def test_stop_on_greedy_success_leaves_click_unexecuted():
    start = np.array([[6, 7, 0]], np.int64)
    history = np.zeros((1, 24, 64, 64), np.uint8)
    lamps = audit.check.lights(1, 477)
    action = np.array([3], np.int8)
    inputs, after = audit.feedback(history, start, action, lamps)
    np.testing.assert_array_equal(audit.prior.read(inputs[:, -2]), start)
    np.testing.assert_array_equal(audit.prior.read(inputs[:, -1]), after)
    policy = audit.maze.render(after, np.array([4]), lamps)
    rows = dict(starts=start, burn=np.array([3]), origin=after, warm=np.array([[3, -1, -1]]), policy=policy)
    assert audit.warmup(rows).tolist() == [1]
    rows["policy"] = inputs[:, -1]
    with pytest.raises(ValueError, match="without a winning click"):
        audit.warmup(rows)
    rows["warm"][0, 1] = 4
    with pytest.raises(ValueError, match="executed a successful click"):
        audit.warmup(rows)


def test_critic_tie_uses_brightness_then_command_order():
    value = np.array([[1, 0, 2, 2, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 1]], np.float32)
    policy = np.zeros((3, 64, 64), np.uint8)
    policy[:, 4, 8] = 255
    policy[0, 4, 38] = 1
    assert audit.rank(value, policy).tolist() == [3, 0, 4]
    policy[0, 4, 28] = 1
    assert audit.rank(value, policy).tolist() == [2, 0, 4]


def test_training_and_development_scores_compared_with_direct_evaluation():
    rng = np.random.default_rng(47701)
    n = audit.COUNT
    origins = rng.integers(6, size=(n, 3), dtype=np.int64)
    paths = rng.integers(5, size=(n, 5, 4), dtype=np.int8)
    paths[:, :, 0] = np.arange(5)
    cursors, goals = rng.integers(-3, 6, size=(2, n, 5, 4), dtype=np.int8)
    inputs = (origins, paths, cursors, goals)
    x = audit.features(*inputs)
    np.testing.assert_array_equal(x, score.features(*inputs), strict=True)
    hit = rng.integers(33, size=(n, 5), dtype=np.int16)
    returns = score.returns(hit)
    weights = score.fit(x[:audit.TRAIN], returns[:audit.TRAIN])
    np.testing.assert_allclose(weights, audit.fit(x, returns), atol=1.e-10)
    proposals = rng.integers(256, size=(n, 64, 64), dtype=np.uint8)
    rows = dict(origin=origins, branches=paths, cursors=cursors, goals=goals,
                policy=proposals, features=x, hit=hit, weights=weights)
    report = audit.diagnostics(rows, x, returns, weights)
    audit.compare(score.diagnostics(rows), report)
    report["dev_stats"]["clicks"] += 1
    with pytest.raises(ValueError, match="clicks"):
        audit.compare(score.diagnostics(rows), report)
