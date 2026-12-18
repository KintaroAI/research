import numpy as np
import pytest
import torch

from cadence import L, MODEL
from cadence_activity import power, summary


def test_measure():
    x = np.array([[1]*8 + [0]*8, [1]*16], dtype=float)
    cv, concentration = summary(x)
    np.testing.assert_equal(cv, [1., 0.])
    np.testing.assert_equal(concentration, [1., .5])
    with pytest.raises(ValueError):
        summary(np.zeros(16))


def test_after_gelu():
    model = L.Model(dict(MODEL, d_model=16, heads=2, layers=2, depth=2, code=4)).eval()
    frames = torch.randint(0, 256, (65, 24, 64, 64), dtype=torch.uint8)
    observed = power(model, frames)
    expected = []
    for block in model.predictor.blocks:
        assert not block.mlp[1]._forward_hooks
        block.mlp[2].register_forward_pre_hook(
            lambda mod, args: expected.append(args[0].detach().double().square().mean((0, 1)).numpy()))
    with torch.inference_mode():
        model.block_codes(model.codes(frames))
    np.testing.assert_allclose(observed, np.stack(expected), rtol=1e-5, atol=1e-8)
