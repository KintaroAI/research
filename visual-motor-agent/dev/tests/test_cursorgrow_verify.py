"""Task 00450. Exercise the independent growth audit with synthetic CPU inputs."""
import numpy as np
import pytest
import torch
from torch import nn

import cursorgrow_verify as audit
import cursor_world
from deepgrowth import extend
from latent_wm import Predictor
from torch.nn.utils import parameters_to_vector


def test_identity_seed_and_unchanged_forecast():
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(5)
        net = Predictor(64, 4, 16, 8, 192, 6, 4, block=2, wide=1).eval()
        old = parameters_to_vector(net.parameters()).numpy()
        added = audit.added(net)
        fresh = parameters_to_vector(added.parameters()).numpy()
        z = torch.randn((2, 6, 64, 4, 4))
        before = net.ahead_block(z)
        extend(net, "cpu")
        actual = parameters_to_vector(net.parameters()).numpy()
        np.testing.assert_array_equal(actual, audit.combine(old, fresh), strict=True)
        torch.testing.assert_close(before, net.ahead_block(z), rtol=0, atol=0)


def test_reconstructed_history_and_deliberate_reset_at_chunk(monkeypatch):
    rows = cursor_world.demonstrations(80, 42202)
    blocks = audit.practice.blocks(rows)
    signals = audit.practice.S.lights(len(rows))
    t = int(np.flatnonzero((rows[:, 3] == 0) & (rows[:, 0] == rows[:, 1]))[0])+1
    clips = audit.windows(rows, blocks, signals, [t])
    assert clips[t].shape == (32, 64, 64)
    original = audit.batch

    def reset(teach, *args):
        changed = teach.copy()
        changed[t-1, 3] = 1
        return original(changed, *args)

    monkeypatch.setattr(audit, "batch", reset)
    with pytest.raises(ValueError, match="window"):
        audit.windows(rows, blocks, signals, [t])


def test_dual_clocks_include_output_norm_and_reject_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OLD", 386)
    monkeypatch.setattr(audit, "NEW", 772)
    t = audit.START+20
    expected = np.repeat(np.array([t, 20, t], np.int32), [2, 386, 384])
    np.testing.assert_array_equal(audit.clocks(t), expected, strict=True)
    vals = {k: np.zeros(772, np.float32) for k in audit.cold.KEYS}
    (tmp_path/"optimizer").mkdir()
    path = tmp_path/f"optimizer/{t}.npz"
    np.savez(path, steps=expected, **vals)
    assert audit.state(tmp_path, t)["mask"].all()
    for i in (0, 2, -1):
        bad = expected.copy()
        bad[i] = 0
        np.savez(path, steps=bad, **vals)
        with pytest.raises(ValueError, match="Adam ages"):
            audit.state(tmp_path, t)


def test_first_step_requires_only_residual_exits_and_final_all_blocks(monkeypatch):
    monkeypatch.setattr(audit, "OLD", 12)
    monkeypatch.setattr(audit, "NEW", 24)
    monkeypatch.setattr(audit, "TAIL", 2)
    layers = nn.ModuleList()
    for i in range(6):
        layer = nn.Module()
        layer.qkv = nn.Linear(1, 1, bias=False)
        layer.proj = nn.Linear(1, 1, bias=False)
        layers.append(layer)
    start = {k: np.zeros(24, np.float32) for k in audit.cold.KEYS}
    after = {k: x.copy() for k, x in start.items()}
    for x in after.values():
        x[11:22:2] = .25
    final = np.ones(24, np.float32)
    assert audit.movement(start, after, final, layers) == [2]*6
    final[20] = 0
    with pytest.raises(ValueError, match="Unchanged final"):
        audit.movement(start, after, final, layers)
    final[20] = 1
    after["m"][10] = 1.
    with pytest.raises(ValueError, match="internal"):
        audit.movement(start, after, final, layers)
    after["m"][10] = 0.
    after["v"][21] = 0.
    with pytest.raises(ValueError, match="Unchanged exit"):
        audit.movement(start, after, final, layers)


def test_two_bias_corrections_on_equal_gradients():
    w = torch.zeros(2, dtype=torch.float32)
    g = torch.tensor([.2, .2])
    ages = torch.tensor([500001, 1], dtype=torch.int32)
    updated, m, v = audit.advance(w, w, w, g, ages)
    expected = -.00003 * (.02/(1-.9**ages.numpy())) / (np.sqrt(.00004/(1-.999**ages.numpy()))+1.e-8)
    np.testing.assert_allclose(updated.numpy(), expected, rtol=1.e-6)
    assert m[0] == m[1] and v[0] == v[1] and updated[0] != updated[1]


def test_only_mature_disagreement_on_new_half(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "END", audit.START+3)
    hits = np.array([False, True, False])
    recorded = dict(errors=np.full((3, 3), .01, np.float32),
                    teacher_loss=np.full((3, 2), .001, np.float32),
                    penalty=np.full(3, .571546, np.float32))
    path = tmp_path/"stream.npz"
    np.savez(path, **recorded)
    assert len(audit.losses(tmp_path, hits)["errors"]) == 3
    recorded["penalty"][0] = 0.
    np.savez(path, **recorded)
    with pytest.raises(ValueError, match="penalty"):
        audit.losses(tmp_path, hits)
    recorded["penalty"][0] = .571546
    recorded["errors"] = np.tile(recorded["errors"], (2, 1))
    np.savez(path, **recorded)
    with pytest.raises(ValueError, match="practice losses"):
        audit.losses(tmp_path, hits)
