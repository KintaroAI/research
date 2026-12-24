"""Additional tests for the original learner and the boundaries of model growth."""
import json

import numpy as np
import pytest
import torch

import deepgrowth as growth
from cursor_train import digest
from deepgrowth_eval import vector
from deepgrowth_train import snapshot
from latent_wm import Predictor
from salience import LocalAdam, Trainer
from torch.nn.utils import parameters_to_vector


def predictor():
    return Predictor(64, 4, 16, 8, 192, 6, 4, block=2, wide=1).eval()


def test_exact_trainable_count_and_no_second_insertion():
    net = predictor()
    growth.extend(net, "cpu")
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 5398400
    assert all(not b.training for b in net.blocks)
    assert [b.mlp[0].out_features for b in net.blocks] == [768]*6 + [800]*2 + [776]*4
    with pytest.raises(ValueError, match="Expected vm-00411"):
        growth.extend(net, "cpu")


def test_transfer_dense_original_and_wrong_clock():
    net = predictor()
    values = parameters_to_vector(net.parameters()).detach()
    learner = Trainer(None, net, values, "Dense", k=growth.WIDTH)
    names = tuple(dict(net.named_parameters()))
    data = np.arange(growth.WIDTH, dtype=np.float32)
    source = dict(steps=np.int32(100000), weights=data, m=-data, v=data+1)
    growth.transfer(learner, source, names)
    for key in ("weights", "m", "v"):
        np.testing.assert_array_equal(getattr(learner.opt, key).numpy(), source[key])
    assert torch.all(learner.opt.steps == 100000) and learner.opt.mask.all()
    with pytest.raises(ValueError, match="optimizer checkpoint"):
        growth.transfer(learner, dict(source, steps=np.int32(0)), names)


def test_snapshot_requires_clocks_and_authentic_weights(tmp_path):
    (tmp_path/"weights").mkdir()
    opt = LocalAdam(torch.zeros(2*growth.WIDTH))
    with pytest.raises(ValueError, match="clocks"):
        snapshot(tmp_path, opt, 0, True)
    opt.steps[:growth.PREFIX] = opt.steps[-384:] = 100000
    snapshot(tmp_path, opt, 0, True)
    np.testing.assert_array_equal(vector(tmp_path, 0, 2*growth.WIDTH), opt.weights.numpy())
    with pytest.raises(ValueError, match="snapshot"):
        vector(tmp_path, 0, growth.WIDTH)
    marker = tmp_path/"state_0.json"
    marker.write_text(json.dumps(dict(tick=0, sha256=digest(b"different weights"))))
    with pytest.raises(ValueError, match="snapshot"):
        vector(tmp_path, 0, 2*growth.WIDTH)
