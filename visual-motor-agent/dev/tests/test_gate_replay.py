"""The direct inference check locks its choice before predicting the future."""
import numpy as np
import torch

from gate_replay import Replay


def test_repeat_follows_one_predictor_per_start():
    class Model:
        def __init__(self, pixel):
            self.pixel = pixel
            self.contexts = []

        def dream(self, x, n):
            self.contexts.append(x.numpy()[:, :, 0, 0].copy())
            return torch.full((len(x), n, 64, 64), self.pixel, dtype=torch.uint8)

    slow, both = Model(0), Model(255)
    m = Replay(slow, both)
    m.reset(3)
    for t in range(64):
        values = [t]*3 if t < 56 else [0, 255, 255 if t >= 60 else 0]
        m.observe(np.broadcast_to(np.array(values, dtype=np.uint8)[:, None, None], (3, 64, 64)), None, None)
    pixels, _ = m.dream(16)
    for model in (slow, both):
        np.testing.assert_array_equal(model.contexts[0][0], np.arange(32, 56))
        np.testing.assert_array_equal(model.contexts[1][0], np.r_[np.arange(40, 56), np.zeros(8)])
    assert (pixels[0] == 0).all() and (pixels[1:] == 255).all()
    np.testing.assert_array_equal(m.log[0][-1], [0, 1, 1])
