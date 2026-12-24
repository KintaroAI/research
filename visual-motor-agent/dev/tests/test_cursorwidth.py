"""Smoke tests for the actual six-block width sweep and its save format."""
import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

from cursorwidth_train import predictor, snapshot, WIDTHS
from deepgrowth_eval import vector
from salience import LocalAdam


@pytest.mark.parametrize("width,count", list(zip(WIDTHS, (2699200, 686080, 177184, 47152, 13240, 2152))))
def test_zero_initial_prediction_rng_and_gradient(width, count):
    state = torch.get_rng_state()
    net = predictor(width, "cpu")
    assert torch.equal(state, torch.get_rng_state())
    assert len(net.blocks) == 6
    assert all(b.heads == 4 and b.mlp[0].out_features == width*4 for b in net.blocks)
    assert sum(p.numel() for p in net.parameters()) == count
    z = torch.linspace(0., 1., 6*64*4*4).reshape(1, 6, 64, 4, 4)
    delta = net.ahead_block(z)
    assert delta.shape == (1, 2, 64, 4, 4) and not delta.any()
    (delta-1.).square().mean().backward()
    assert net.out.weight.grad.any() and not net.inp.weight.grad.any()
    assert torch.equal(parameters_to_vector(net.parameters()),
                       parameters_to_vector(predictor(width, "cpu").parameters()))


def test_snapshots_require_step_and_mask_and_save_both_endpoints(tmp_path):
    (tmp_path/"weights").mkdir()
    (tmp_path/"audit").mkdir()
    opt = LocalAdam(torch.ones(5))
    snapshot(tmp_path, opt, 0)
    np.testing.assert_array_equal(vector(tmp_path, 0, 5), opt.weights.numpy())
    with pytest.raises(ValueError, match="Adam clocks"):
        snapshot(tmp_path, opt, 1)
    opt.steps.fill_(100000)
    with pytest.raises(ValueError, match="Adam clocks"):
        snapshot(tmp_path, opt, 100000)
    opt.mask.fill_(True)
    snapshot(tmp_path, opt, 100000)
    with np.load(tmp_path/"audit/100000.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(vector(tmp_path, 100000, 5), f["weights"])
        assert not f["m"].any() and not f["v"].any()
