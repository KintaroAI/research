"""Task 496. Check simulator axes, paired scoring and warm initialization."""
import numpy as np
import torch

import navsecond as exp


def test_changed_axes_use_external_commands():
    data = dict(next=np.array([[0, 1, 2, 3], [2, 2, 3, 0]]))
    np.testing.assert_array_equal(exp.controls(data, 'A'), [[1, 0, 2, 3], [2, 2, 3, 0]])
    np.testing.assert_array_equal(exp.controls(data, 'B'), [[0, 1, 3, 2], [2, 2, 0, 3]])
    np.testing.assert_array_equal(data['next'][0], [0, 1, 2, 3])


def test_joint_requires_same_state_and_button_and_excludes_shared_stops():
    states = np.array([[0, 5, 0], [1, 5, 0]])
    data = dict(states=states, next=np.array([[0, 1, 0, 0], [1, 1, 0, 1]]))
    table = dict(decoded=states, predictions=states[data['next']], samples=states[data['next']])
    rows = exp.mapped(dict(A=table, B=table), np.array([[1, 0, 2, 3], [0, 1, 3, 2]]))
    rows['A']['predictions'][0, 0] = states[0]
    rows['B']['predictions'][0, 1] = states[0]
    score = exp.movement(data, rows)
    assert score['n'] == 4 and score['n_v'] == score['n_h'] == 2
    assert score['both'] == score['both_h'] == 2 and score['both_v'] == 0
    for key in 'AB':
        assert score[key]['correct'] == 7 and score[key]['conflict'] == 3
        assert score[key]['v_conflict'] == 1 and score[key]['h_conflict'] == 2


def test_loaded_weights_survive_initialization_and_default_stays_zero():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(496)
        net = exp.dyn.Dynamics(width=4).requires_grad_(False)
        layer = torch.nn.Identity()
        features = torch.rand(3, 64, 4, 4)
        cues = torch.rand(3, 5)
        table = torch.tensor([[0, 1, 0, 2], [0, 1, 1, 1], [2, 2, 0, 2]])
        args = net, layer, features, cues, table, torch.tensor(.1)
        weights = torch.randn(5, 4, 4)
        copy = weights.clone()
        _, warm = exp.trial.learn(*args, steps=1, initial_state=dict(weight=weights))
        _, fresh = exp.trial.learn(*args, steps=1)
        np.testing.assert_array_equal(warm['weights'][0], copy.numpy())
        np.testing.assert_array_equal(weights.numpy(), copy.numpy())
        assert not fresh['weights'][0].any()
