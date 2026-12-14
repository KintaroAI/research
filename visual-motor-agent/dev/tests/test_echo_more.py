"""A reader's tests for --echo 1 (task 00168), beside the echo tests of tests/test_block.py: learning with a LIVELY
predictor (the committed learning test is at birth, where the predictor says nothing), and where a shorter past stands."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import latent_wm as L  # noqa: E402

SMALL = dict(window=8, d_model=32, layers=2, heads=2, depth=4, code=8)


def lively(seed=0, window=8, block=3):
    torch.manual_seed(seed)
    m = L.Model(dict(SMALL, window=window, tokens=16, block=block, echo=1))
    p = m.predictor
    with torch.no_grad():
        p.out.weight.normal_(std=0.1), p.when.normal_(std=0.5), p.where.normal_(std=0.5)
        for q in m.eye.parameters():
            q.mul_(4.0)
    return m.eval()


def test_echo_learning_is_held_against_the_blocks_own_frames_in_order():
    m = lively(seed=1)
    frames = torch.randint(0, 256, (4, 8, 64, 64), dtype=torch.uint8)
    seen, real = [], m.predictor.ahead_block
    m.predictor.ahead_block = lambda z, x=None, sigma=None: (seen.append(z.detach().clone()), real(z, x, sigma))[1]
    paint, code, pix = m.losses(frames)
    m.predictor.ahead_block = real
    with torch.no_grad():
        z, x = m.codes(frames), frames.float() / 255.0
        assert len(seen) == 1 and torch.equal(seen[0], z[:, :5])                     # the predictor is given the first 5 frames' codes and nothing else
        pred = z[:, 4:5] + real(z[:, :5])
        assert float((real(z[:, :5]) ** 2).mean()) > 1e-4
        assert torch.allclose(code, F.mse_loss(pred, z[:, 5:]), atol=1e-7) and torch.allclose(pix, F.mse_loss(m.paint(pred), x[:, 5:]), atol=1e-7)
        assert abs(float(F.mse_loss(pred, z[:, 5:].flip(1))) - float(code)) > 1e-6
        assert abs(float(F.mse_loss(m.paint(pred), x[:, 4:7])) - float(pix)) > 1e-7
        # learning and the dream are one computation: the dream's first block from the window's first 5 frames
        d = m.dream(frames[:, :5], 3)
        assert torch.equal(d, (m.paint(pred) * 255.0).round().clamp(0, 255).to(torch.uint8))
    other = frames.clone()
    other[:, 5:] = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8)
    out = []
    m.predictor.ahead_block = lambda z, x=None, sigma=None: (out.append(real(z, x, sigma)), out[-1])[1]
    m.losses(frames), m.losses(other)
    m.predictor.ahead_block = real
    assert torch.equal(out[0], out[1]) and float(out[0].abs().max()) > 1e-3         # the block's true frames do not reach the prediction (which is not 0)


def test_echo_a_shorter_past_stands_just_before_the_blocks_places():
    m = lively(seed=2, window=12, block=3)                                           # the past: up to 9 frames, at places 0 .. 8
    p = m.predictor
    z = torch.randn(2, 4, 8, 4, 4)                                                   # 4 frames: places 5 .. 8
    bump = torch.randn(1, 32)
    with torch.no_grad():
        a = p.ahead_block(z)
        for t in range(12):
            keep = p.when[t].clone()
            p.when[t] += bump
            moved = not torch.allclose(p.ahead_block(z), a, atol=1e-6)
            p.when[t] = keep
            assert moved == (5 <= t <= 8), t
        # a past of 2 frames (shorter than the block) is filled up in front: places 6 .. 8
        s = z[:, 2:]
        a = p.ahead_block(s)
        for t in range(12):
            keep = p.when[t].clone()
            p.when[t] += bump
            moved = not torch.allclose(p.ahead_block(s), a, atol=1e-6)
            p.when[t] = keep
            assert moved == (6 <= t <= 8), t


def test_echo_every_one_of_the_last_frames_sees_the_frames_after_it_and_earlier_ones_do_not():
    m = lively(seed=3)
    p = m.predictor
    z = torch.randn(2, 5, 8, 4, 4)
    with torch.no_grad():
        a = p.ahead_block(z)
        other = z.clone()
        other[:, 4] += 1.0                                                           # the LAST real frame reaches the block's first frame (given out at place 2)
        assert (p.ahead_block(other)[:, 0] != a[:, 0]).flatten(1).any(-1).all()
        # an earlier frame's own tokens stay causal: inside the transformer, frames 0 and 1 do not move when frames 2 .. 4 change
        def inner(zz):
            xx = (p.inp(p.split(zz)) + p.when[0:5] + p.where).reshape(2, 5 * 16, -1)
            for b in p.blocks:
                xx = b(xx, p.block_mask(5))
            return xx
        x0, x1 = inner(z), inner(torch.cat([z[:, :2], z[:, 2:] + 1.0], 1))
        assert torch.equal(x0[:, :2 * 16], x1[:, :2 * 16]) and not torch.equal(x0[:, 2 * 16:], x1[:, 2 * 16:])
