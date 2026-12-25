"""Task 00452. Check paired inputs, denoising targets, shape, and move display."""
import numpy as np
import pytest
import torch

import boardvision as bv
from boardvision_eval import reconstruct
from boardvision_moves import caption, noise


def test_layout_separation_and_matched_commands():
    data = bv.schedule(4)
    pool = data["pool"]
    assert len(pool) == len(set(map(tuple, pool))) == 36923
    held = set(map(tuple, bv.play.trials()[:180, :2]))
    assert not held.intersection(map(tuple, pool[:, :2]))
    for c, g, b in pool:
        assert b not in (c, g, *bv.world.reserved(g))
    boards = pool[data["order"]].reshape(4, 2, 24, 3)
    assert ((boards[..., 0] == boards[..., 1]).sum(-1) == 4).all()
    assert ((boards[..., 2] < 0).sum(-1) == 8).all()
    assert (data["commands"][:, :24] == -1).all()
    assert set(data["commands"][:, 24:].flat) == set(range(5))


def test_stream_uses_same_labels_with_or_without_noise(monkeypatch):
    plan = bv.schedule(2)
    choice, order = np.unique(plan["order"].ravel(), return_inverse=True)
    plan["pool"] = plan["pool"][choice]
    plan["order"] = order.reshape(2, bv.BATCH).astype(np.int32)
    monkeypatch.setattr(bv, "LIGHTS", 32)
    plan["lights"] %= 32
    stream = bv.Stream(plan, "cpu")
    x, target = stream.batch(0, "Clean", None)
    assert torch.equal(x, target)
    light = bv.squares.lights(32, 45202)
    for j, clip in enumerate(target.numpy()):
        c, g, b = plan["pool"][plan["order"][0, j]]
        cmd = plan["commands"][0, j]
        act = "?" if cmd == -1 else "UDLRC"[cmd]
        lamps = light[plan["lights"][0, j]]
        expected = bv.squares.signal(c, g, act, lamps) if b < 0 else bv.world.signal(c, g, b, act, lamps)
        np.testing.assert_array_equal(clip, expected)
    noisy, labels = stream.batch(0, "Denoise", torch.Generator().manual_seed(13))
    assert torch.equal(target, labels)
    changed = (noisy != target).flatten(1).any(1)
    assert torch.equal(changed, stream.sigma[0] > 0) and changed.any() and not changed.all()
    second, _ = stream.batch(0, "Denoise", torch.Generator().manual_seed(14))
    assert not torch.equal(noisy, second)


def test_loss_penalizes_blur_and_brightness():
    target = torch.zeros(2, 4, 8, 8)
    target[..., 4:] = 1
    assert bv.loss(target, target) == 0.
    bright = target.clone()
    bright[..., 6] = .75
    dark = target.clone()
    dark[..., 1] = .25
    assert bv.loss(bright, target) > bv.loss(dark, target) > 0
    flat = torch.full_like(target, .5)
    alternating = flat.clone()
    alternating[..., ::2] = -.5
    assert bv.loss(target+alternating, target) > bv.loss(target+flat, target)


def test_individual_decoded_frames_across_batch_boundary():
    class Codec:
        def codes(self, batch):
            return torch.zeros(len(batch), 1, 64, 4, 4)

        def paint(self, z):
            return torch.arange(4).view(1, 4, 1, 1).expand(len(z), 4, 64, 64)/3
    x = torch.zeros(65, 4, 64, 64, dtype=torch.uint8)
    out = reconstruct(Codec(), x)
    assert out.shape == x.shape
    assert out[64, :, 0, 0].tolist() == [0, 85, 170, 255]
    with pytest.raises(ValueError):
        reconstruct(Codec(), x[:, :1])


def test_noise_does_not_edit_reference():
    clean = np.full((2, 8, 64, 64), 123, np.uint8)
    result = noise(clean)
    np.testing.assert_array_equal(result, noise(clean))
    assert (clean == 123).all() and len(np.unique(result[0, 4:], axis=0)) == 4
    assert "new target" in caption(6, "C")
    assert "complete" in caption(13, "C")
    assert "left" in caption(0, "L")
