"""Task 00183. Script convention, channel dropout, gradients and replay alignment."""
from pathlib import Path

import numpy as np
import pytest
import torch

import camera_wm as A
import latent_wm as L


SMALL = dict(clip=4, block=8, window=32, joint=1, wide=1, tokens=16, d_model=24, heads=2,
             layers=1, batch=2, depth=3, code=6)


def ready(commands=1):
    torch.manual_seed(12)
    m = A.Model(dict(SMALL, commands=commands))
    torch.nn.init.normal_(m.predictor.out.weight, std=.21)
    return m


def test_translations():
    img = np.random.default_rng(1).integers(0, 256, (3, 4, 13, 17), dtype=np.uint8)
    offsets = np.arange(-15, 9).reshape(3, 4, 2)
    moved = A.translate(img, offsets)
    for i, j in np.ndindex((3, 4)):
        x, y = offsets[i, j]
        np.testing.assert_array_equal(moved[i, j], np.roll(img[i, j], (-y, -x), (0, 1)))
    np.testing.assert_array_equal(A.translate(moved, -offsets), img)
    with pytest.raises(ValueError):
        A.translate(img, offsets * .5)


def test_script_prefix():
    moves = A.script(9000, [1, 183])
    assert not moves[0].any()
    np.testing.assert_array_equal(moves[:23], A.script(23, [1, 183]))
    lengths = np.linalg.norm(moves, axis=1)
    assert set(lengths) == {0., 1., np.sqrt(2), 2.}
    assert .18 < np.mean(lengths == 0.) < .32
    switches = np.where((np.diff(moves, axis=0) != 0).any(1))[0]
    assert np.diff(switches).min() >= 4


def test_view_and_replay():
    v, m = A.View(300, 1), ready()
    frame = torch.arange(64**2).reshape(64, 64)
    for tick in range(1, 280):
        got = v.observe(m, tick, frame)
        offset = v.script[:tick].sum(0)
        np.testing.assert_array_equal(got, A.translate(frame.numpy(), offset))
        i = tick - 1
        np.testing.assert_array_equal(m.plan[0], v.script[max(0, i-24):i+8])
    v.replay(m, [50, 0], 32)
    np.testing.assert_array_equal(m.plan, np.stack([v.script[50:82], v.script[:32]]))


def test_conditioning_matches_eight_when_channel_missing():
    m, other = ready(), ready(0)
    torch.testing.assert_close(m.state_dict(), other.state_dict(), rtol=0, atol=0)
    base = L.Model(SMALL)
    base.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("predictor.command.")})
    inputs = torch.randint(0, 256, (2, 24, 64, 64), dtype=torch.uint8)
    plan = torch.randint(-1, 2, (2, 128, 2))
    target = base.dream(inputs, 100)
    for out in (m.forecast(inputs, plan, 100, shown=False), other.forecast(inputs, -plan, 100)):
        torch.testing.assert_close(out, target, rtol=0, atol=0)
    assert (m.forecast(inputs, plan, 100) != m.forecast(inputs, -plan, 100)).any()
    with pytest.raises(ValueError, match="complete"):
        m.forecast(inputs, plan[:, :-1], 100)


def test_time_alignment_and_causal_rollout(monkeypatch):
    m = ready()
    obs = torch.randint(0, 256, (1, 24, 64, 64), dtype=torch.uint8)
    commands = torch.arange(48*2).reshape(1, 48, 2)
    original = m.predict
    seen = []
    def watch(past, moves, shown):
        seen.append(moves)
        return original(past, moves, shown)
    monkeypatch.setattr(m, "predict", watch)
    a = m.forecast(obs, commands, 17)
    assert len(seen) == 3
    for i, given in enumerate(seen):
        torch.testing.assert_close(given, commands[:, 8*i:8*i+32])
    later = commands.clone()
    later[:, 32:] += 100
    b = m.forecast(obs, later, 17)
    assert torch.equal(a[:, :8], b[:, :8])


@pytest.mark.parametrize("mode", [0, 1])
def test_target_isolation_and_movement_gradients(mode):
    m = ready(mode)
    x = torch.randint(256, (2, 32, 64, 64)).float().requires_grad_()
    m.plan = torch.randn(2, 32, 2, requires_grad=True)
    torch.manual_seed(1)
    rec, code, pixels = m.losses(x)
    g, dm = torch.autograd.grad(code, (x, m.plan), retain_graph=True)
    assert torch.count_nonzero(g[:, :24]) and not torch.count_nonzero(g[:, 24:])
    for part in (dm[:, :24], dm[:, 24:]):
        assert bool(part.abs().sum()) == bool(mode)
    assert torch.autograd.grad(rec, m.plan, allow_unused=True)[0] is None
    params = list(m.predictor.command.parameters())
    grads = torch.autograd.grad(pixels, params)
    assert all(bool(t.abs().sum()) == bool(mode) for t in grads)


def test_live_training_and_reload(tmp_path):
    for mode in (1, 0):
        run = tmp_path / str(mode)
        m = A.life(str(Path(__file__).resolve().parents[1] / "configs/W1_discs.json"), 1, run,
                   commands=mode, steps=36, device="cpu", save_every=36, log_every=18, **SMALL)
        restored = A.load(run / "ckpt_final.pt")
        torch.testing.assert_close(m.state_dict(), restored.state_dict())
        np.testing.assert_equal(np.load(run / "commands.npy"), A.script(44, [1, 183]))
    assert (tmp_path / "1/replay.sha256").read_bytes() == (tmp_path / "0/replay.sha256").read_bytes()
