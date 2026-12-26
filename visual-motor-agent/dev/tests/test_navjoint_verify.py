"""Task 491. Check timing, collapse diagnostics and training-only initialization."""
import numpy as np
import pytest
import torch

import navjoint_verify as audit


def example():
    x = np.linspace(.05, -.12, 131*9, dtype=np.float32).reshape(131, 9)
    y = torch.from_numpy(x.copy())
    for j in range(1, len(y)):
        y[j] = torch.lerp(y[j-1], y[j], .005)
    return x, y.numpy()


def test_every_teacher_step_uses_new_online_weights_with_no_chunk_gap():
    x, y = example()
    assert audit.ema_trace(x, y, x[0], x[-1], y[-1], 130) < 1e-8
    y[65] = y[64]+.005*(x[64]-y[64])
    with pytest.raises(ValueError, match="Incorrect EMA"):
        audit.ema_trace(x, y, x[0], x[-1], y[-1], 130)


def test_final_checkpoint_must_match_teacher_not_online():
    x, y = example()
    with pytest.raises(ValueError, match="terminal target"):
        audit.ema_trace(x, y, x[0], x[-1], x[-1], 130)
    y[12, 4] = np.nan
    with pytest.raises(ValueError, match="Incorrect EMA"):
        audit.ema_trace(x, y, x[0], x[-1], y[-1], 130)


def test_spread_measures_across_state_changes_not_fixed_spatial_biases():
    old = np.array([[2., 7.], [4., 9.]])
    score = audit.moments(old, old+3)
    assert score == dict(spread=1., prior_spread=1., drift=3.)
    assert audit.moments(old, np.stack([old[0], old[0]]))["spread"] == 0


def test_initial_objective_uses_the_same_start_prediction_at_all_four_steps(monkeypatch):
    # Every move switches between cells of code 0 and 2, so only steps 1 and 3 incur loss.
    data = dict(states=np.array([[0], [2]]), next=np.array([[1]*4, [0]*4]))
    monkeypatch.setattr(audit, "encodings", lambda _, states: states)
    assert audit.first_loss(None, data, .5) == 4
