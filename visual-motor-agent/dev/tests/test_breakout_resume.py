"""A court reconstruction must also preserve unseen state through the next serve."""
from pathlib import Path

import numpy as np
import pytest
import torch

from world.breakout_world import BreakoutConfig, BreakoutWorld
import progressive_wm as P
from test_progressive_wm import identical


@pytest.mark.parametrize("bricks,lag", [(False, 6), (False, 0), (True, 0)])
def test_resume_after_observing(bricks, lag):
    config = BreakoutConfig(bricks=bricks, auto_lag=lag)
    a, b = (BreakoutWorld(4, config, seed) for seed in (7, 55))
    move = np.zeros((4, 3))
    for _ in range(67):
        a.step(move)
    b.observe()
    checkpoint = a.get_state()
    b.set_state(checkpoint)
    np.testing.assert_equal(a.observe(), b.observe())
    for _ in range(171):
        a.step(move)
        b.step(move)
        np.testing.assert_equal(a.observe(), b.observe())
    np.testing.assert_equal(a.get_state(), b.get_state())
    # Restoring again must still produce the same stream.
    b.set_state(checkpoint)
    for _ in range(171):
        b.step(move)
    np.testing.assert_equal(a.get_state(), b.get_state())
    with pytest.raises(ValueError):
        BreakoutWorld(2, config).set_state(checkpoint)


@pytest.mark.parametrize("mode", ["ramp", "always"])
def test_replay_and_optimizer_resume_on_court(tmp_path, mode):
    config = str(Path(__file__).resolve().parents[1] / "configs/W1_breakout.json")
    kwargs = dict(config=config, seed=1, device="cpu", window=32, block=8, clip=4, tokens=16,
                  wide=1, joint=1, code=4, depth=2, d_model=16, layers=1, heads=2, batch=2,
                  save_every=12, log_every=12, span=48, steps=96, curriculum=mode)
    original, resumed = tmp_path / "full", tmp_path / "resumed"
    P.life(out=original, **kwargs)
    P.life(out=resumed, resume=original / "state_00000048.pt", **kwargs)
    a, b = [torch.load(p / "state_00000096.pt", weights_only=True) for p in (original, resumed)]
    identical(a, b)
