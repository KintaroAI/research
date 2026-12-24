"""Small synthetic inputs only for the independent direction verifier."""
import numpy as np
import pytest

import movecheck_stats as check


def test_native_click_tie_and_vertical_shortcut():
    boards = np.array([[6, 0], [0, 6], [7, 0], [6, 7], [6, 0]], np.int16)
    truth = check.labels(boards)
    assert truth.tolist() == [0, 1, 2, 3, 0]
    # On the third board Up reduces distance but the demonstrator says Left.
    pred = np.array([4, 1, 0, 3, 5], np.uint8)
    row = check.metric(boards, truth, pred)
    assert row["correct"] == 2 and row["closer"] == 3 and row["balanced"] == 50
    assert row["confusion"][0] == [0, 0, 0, 0, 1, 1]


@pytest.mark.parametrize("width", [5, 48])
def test_independent_ridge_heads_and_controls(width):
    rng = np.random.default_rng(23)
    fit = np.repeat(np.arange(4), 5)
    y = check.targets(fit)
    expected = np.eye(4)[fit]
    np.testing.assert_array_equal(y[:, :4], expected)
    np.testing.assert_array_equal(y[:, 4:8], np.random.default_rng(42702).permutation(expected))
    pairs = np.array([[6, 0], [0, 6], [1, 0], [0, 1]], np.int16)
    labels = check.labels(pairs)
    inputs = rng.normal(size=(len(labels)+len(fit), width)).astype(np.float32)
    centered = inputs[4:].astype(np.float64)
    bias = centered.mean(axis=0)
    centered -= bias
    # Independent reference via the augmented least squares objective.
    penalty = 0.001*np.square(centered).sum()
    design = np.vstack((centered, np.sqrt(penalty)*np.eye(width)))
    rhs = np.vstack((y-.25, np.zeros((width, y.shape[1]))))
    w = np.linalg.lstsq(design, rhs, rcond=None)[0]
    weights = np.vstack((w, .25-bias@w))
    pred = check.predict(inputs[:4], weights)
    locked = np.zeros((width+1, 4))
    locked[-1, 3] = 1
    actual = np.stack([pred[0], np.full(4, 3, np.uint8)])
    args = (inputs, y, pairs, labels, weights[:, :4], actual, pred[1:], locked)
    _, scores = check.head(*args)
    assert scores["locked"]["correct"] == 1
    assert 0 <= scores["null_mean"] <= scores["null_max"] <= 100
    actual[1, 0] = 0
    with pytest.raises(AssertionError):
        check.head(*args)
    actual[1, 0] = 3
    pred[4, 2] = (pred[4, 2]+1) % 4
    with pytest.raises(AssertionError):
        check.head(*args)


def test_zero_variance_and_first_class_ties():
    x = np.full((12, 19), 4, np.float32)
    heads = check.solve(x, check.targets(np.repeat(np.arange(4), 3)))
    assert not heads[:-1].any()
    assert np.all(heads[-1] == .25)
    assert not check.predict(x, heads).any()


def test_thresholds_use_balanced_readouts_and_strict_null_comparison():
    def score(per_class):
        cm = np.zeros((4, 6), int)
        np.fill_diagonal(cm, per_class)
        cm[:, 5] = [15, 15, 75, 75]-cm.sum(axis=1)
        return dict(confusion=cm.tolist())

    good = score((12, 12, 60, 60))
    baseline = score((10, 10, 55, 55))
    rows = {"0": dict(features={"L6": dict(locked=baseline, refit=baseline)}),
            "100000": dict(features={"L6": dict(locked=score((13, 13, 70, 70)))}),
            "300000": dict(features={"L6": dict(locked=good, refit=good, null_max=79+2/3),
                                    "vision": dict(refit=baseline)})}
    assert check.decisions(rows) == dict(locked_useful=True, refit_advantage=True)
    rows["300000"]["features"]["L6"].update(null_max=80, locked=score((12, 12, 59, 60)))
    assert check.decisions(rows) == dict(locked_useful=False, refit_advantage=False)
