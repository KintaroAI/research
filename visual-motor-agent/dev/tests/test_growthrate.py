"""Checks for rate separation in the actual layout, plus motion thresholds."""
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

from deepgrowth import extend, original, PREFIX, WIDTH
from growthrate_motion import comparable
from growthrate_train import configure, LR, NEW, RATES
from latent_wm import Predictor
from salience import Trainer


def test_motion_comparison_uses_exact_counts_per_world():
    scores = {"100000": {"counts": {"food": {"n": 2048, "hits": 1300},
                                    "poison": {"n": 2048, "hits": 1400}}},
              "200000": {"counts": {"ball": {"n": 1005, "hits": 375}}}}
    trial = deepcopy(scores)
    trial["100000"]["counts"]["food"]["hits"] -= 205
    trial["100000"]["counts"]["poison"]["hits"] -= 204
    trial["200000"]["counts"]["ball"]["hits"] -= 100
    assert comparable(trial, scores) == dict(food=False, poison=True, ball=True)
    trial["200000"]["counts"]["ball"]["hits"] -= 1
    assert not comparable(trial, scores)["ball"]
    trial["200000"]["counts"]["ball"]["n"] = 1004
    with pytest.raises(ValueError, match="denominator"):
        comparable(trial, scores)


@pytest.mark.parametrize("arm", RATES)
def test_original_and_new_rates_include_both_ends_of_flat_vector(arm):
    net = extend(Predictor(64, 4, 16, 8, 192, 6, 4, block=2, wide=1), "cpu")
    values = parameters_to_vector(net.parameters()).detach()
    learner = Trainer(None, net, values, "Dense", lr=LR, k=len(values))
    full = configure(learner, arm)
    assert learner.k == (WIDTH if arm == "Frozen" else WIDTH*2)
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert trainable == learner.k
    # The optimizer for the frozen arm must share storage with the saved full vectors.
    if arm == "Frozen":
        assert learner.opt.weights.data_ptr() == full.weights[NEW].data_ptr()
        assert not net.norm.bias.requires_grad and not net.inp.bias.requires_grad
    else:
        assert (full.lr[NEW] == LR).all() and (original(full.lr) == RATES[arm]).all()
    assert all(p.requires_grad for p in net.blocks[6:].parameters())
    # Measure one Adam step from a fixed nonzero value. Random embeddings above
    # two have float32 spacing larger than the tolerance of this absolute check.
    full.weights.fill_(0.25)
    before = full.weights.clone()
    learner.opt.advance(torch.ones_like(learner.opt.weights),
                        torch.ones_like(learner.opt.mask))
    diff = (before-full.weights).numpy()
    assert diff.shape == (2*WIDTH,)
    np.testing.assert_allclose(diff[NEW], LR, rtol=0, atol=6.e-8)
    old = np.r_[diff[:PREFIX], diff[PREFIX+WIDTH:]]
    np.testing.assert_allclose(old, RATES[arm], rtol=0, atol=6.e-8 if arm != "Frozen" else 0)
    assert old.size == WIDTH
