"""Task 00182. A persistent observation stream, masked replay and state interventions."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))
import latent_wm as L
import memory_wm as M

BASE = dict(window=32, block=8, wide=1, clip=4, joint=1, tokens=16)
SMALL = dict(BASE, depth=4, d_model=32, layers=2, heads=2, batch=2, pix=.65)


def model(mode):
    torch.manual_seed(22)
    m = M.Model(dict(SMALL, memory=mode))
    # At initialization the output projection is zero, so earlier activations
    # have no effect until the first predictor update.
    torch.nn.init.normal_(m.predictor.out.weight, std=.08)
    return m


@pytest.mark.parametrize("seed", [1, 2])
def test_paired_initialization_and_replay_masks(seed):
    torch.manual_seed(seed)
    original = L.Model(BASE)
    expected = np.array([0, 0, 0, 0, 8, 16, 24, 32], np.uint8)[
        np.random.default_rng([seed, 182]).integers(8, size=(10, 8))]
    states = []
    for mode in M.MODES:
        torch.manual_seed(seed)
        m = M.Model(dict(BASE, memory=mode))
        assert m.train_window == 72 and m.cfg["window"] == 32
        assert m.predictor.window == 9 and m.predictor.mask.shape == (144, 144)
        state = m.state_dict()
        states.append(state)
        for key, value in original.state_dict().items():
            actual = state[key][1:] if key == "predictor.when" else state[key]
            assert torch.equal(actual, value)
        for batch in expected:
            torch.rand(31)
            np.testing.assert_array_equal(m.draw_gaps(8), batch)
        assert m.mask_log == expected.tobytes()
    torch.testing.assert_close(*states, rtol=0, atol=0)


def recurrence(memory, grids, flags):
    """Build each gated update separately, with one state vector per position."""
    cell = memory.gru
    state = torch.zeros(len(grids), 4, 4, 64)
    for grid, missing in zip(grids.unbind(1), flags.unbind(1)):
        mark = missing[:, None, None, None].expand(-1, 1, 4, 4)
        inputs = torch.cat([grid.masked_fill(mark, 0), mark.float()], 1)
        x = F.silu(F.conv2d(inputs, memory.mix.weight, memory.mix.bias, padding=1))
        r, u, n = F.linear(x.permute(0, 2, 3, 1), cell.weight_ih_l0, cell.bias_ih_l0).chunk(3, -1)
        a, b, c = F.linear(state, cell.weight_hh_l0, cell.bias_hh_l0).chunk(3, -1)
        new = torch.tanh(n + torch.sigmoid(r + a) * c)
        state = new + torch.sigmoid(u + b) * (state - new)
    return state.permute(0, 3, 1, 2)


@pytest.mark.parametrize("mode", M.MODES)
def test_masked_training_isolation_and_gradients(mode, monkeypatch):
    m = model(mode)
    gaps = np.array([0, 8, 16, 24, 32], dtype=np.uint8)
    monkeypatch.setattr(m, "draw_gaps", lambda batch: gaps)
    calls = []
    predict = m.predict

    def record(ctx):
        result = predict(ctx)
        calls.append((ctx, result))
        return result

    monkeypatch.setattr(m, "predict", record)
    x = torch.randint(256, (len(gaps), 72, 64, 64)).float().requires_grad_()
    rec, code, pixels = m.losses(x)
    (state, recent, missing), pred = calls[0]
    assert state.shape == (len(gaps), 64, 4, 4)
    observed, target = m.codes(x[:, :64]), m.codes(x[:, 64:])
    mask = torch.tensor([[i >= 16 - int(g) // 4 for i in range(16)] for g in gaps])
    assert torch.equal(missing, mask[:, -6:])
    assert torch.equal(recent, observed[:, -6:].masked_fill(missing[..., None, None, None], 0))
    start = 0 if mode == "carry" else 10
    expected = recurrence(m.predictor.memory, observed[:, start:], mask[:, start:])
    torch.testing.assert_close(state, expected, rtol=1e-5, atol=1e-7)
    assert rec == F.mse_loss(m.paint(torch.cat([observed, target], 1)), x / 255)
    assert code == F.mse_loss(pred, target.detach())
    assert pixels == F.mse_loss(m.paint(pred), x[:, 64:] / 255)

    # Perturb every hidden frame and every real target. Forecast inputs and
    # predictions stay identical while the clean reconstruction targets change.
    other = x.detach().clone()
    dx, = torch.autograd.grad(code, x, retain_graph=True)
    for i, gap in enumerate(gaps):
        end = 64 - int(gap)
        other[i, end:] = 255 - other[i, end:]
        assert not dx[i, end:].any()
        if mode == "carry":
            assert dx[i, :4].any()
        else:
            assert not dx[i, :40].any()
            if gap >= 24:
                assert not dx[i].any()
    assert m.losses(other)[0].item() != rec.item()
    torch.testing.assert_close(calls[0], calls[1], rtol=0, atol=0)
    codec, predictor = m.painters(), list(m.predictor.parameters())
    gradients = torch.autograd.grad(rec + .65 * pixels, codec, retain_graph=True)
    gradients += torch.autograd.grad(code + .65 * pixels, predictor)
    L.update(m, torch.optim.SGD(codec, lr=.1), torch.optim.SGD(predictor, lr=.1), x.detach())
    for param, grad in zip(codec + predictor, gradients):
        torch.testing.assert_close(param.grad, grad, rtol=1e-5, atol=1e-9)
    assert all(p.grad.abs().sum() > 0 for p in m.predictor.memory.parameters())


@pytest.mark.parametrize("mode", M.MODES)
@torch.no_grad()
def test_interventions_and_feedback_use_only_the_context(mode):
    m = model(mode).eval()
    x = torch.randint(256, (2, 64, 64, 64), dtype=torch.uint8)
    ctx = m.context(x)
    for gap in (32, 64):
        state, recent, flags = masked = m.advance_gap(ctx, gap)
        torch.testing.assert_close(masked, m.context(x, gap=gap), rtol=0, atol=0)
        assert flags.all() and not recent.any()
        if mode == "recent":
            assert torch.equal(state[0], state[1])
        elif gap == 32:
            assert not torch.equal(state[0], state[1])
        assert torch.equal(m.roll((state.flip(0), recent, flags), 8), m.roll(masked, 8).flip(0))
        reset = m.roll((torch.zeros_like(state), recent, flags), 8)
        assert torch.equal(reset[0], reset[1])

    # Include partially missing history while it rolls out of the six direct positions.
    masked = m.advance_gap(ctx, 8)
    z = torch.cat([m.codes(x), torch.zeros(2, 2, 64, 4, 4)], 1)
    flags = torch.arange(18).expand(2, -1) >= 16
    output = []
    for _ in range(13):
        start = 0 if mode == "carry" else -6
        memory = m.predictor.memory(z[:, start:], flags[:, start:])
        block = z[:, -1:] + m.predictor.ahead_block(torch.cat([memory[:, None], z[:, -6:]], 1))
        output.append(block)
        z = torch.cat([z, block], 1)
        flags = F.pad(flags, (0, 2), value=False)
    expected = (m.paint(torch.cat(output, 1)[:, :25]) * 255).round().byte()
    m.eye.register_forward_pre_hook(lambda *args: pytest.fail("Forecast re-encoded pixels"))
    assert torch.equal(m.roll(masked, 100), expected)


@pytest.mark.parametrize("mode", M.MODES)
@torch.no_grad()
def test_all_four_stream_alignments_and_repeatable_dreams(tmp_path, mode):
    m = model(mode).eval()
    L.save(m, tmp_path / "ckpt_final.pt")
    run = M.Latent(tmp_path, device="cpu")
    run.reset(2)
    x = torch.randint(256, (2, 69, 64, 64), dtype=torch.uint8)
    for n, frame in enumerate(x.unbind(1), start=1):
        run.observe(frame.numpy(), np.full((2, 2), n), None)
        if n in (1, 2, 3, 4, 5, 23, 24, 25, 61, 62, 63, 64, 65, 69):
            ctx = run.stream.phases[run.stream.index]
            torch.testing.assert_close(ctx, m.context(x[:, :n]), rtol=1e-5, atol=1e-7)
            expected = m.dream(x[:, :n], 17).numpy()
            for _ in range(2):
                actual, body = run.dream(17)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(body, n)
            assert run.dream(8, frames=False)[0] is None
    run.reset(1)
    run.observe(x[:1, -1].numpy(), np.zeros((1, 2)), None)
    np.testing.assert_array_equal(run.dream(8)[0], m.dream(x[:1, -1:], 8).numpy())
    live = M.Stream(m)
    for i, frame in enumerate(x[0, :8]):
        assert torch.equal(live.next_frame(frame), m.dream(x[:1, :i+1], 1)[0, 0])


@pytest.mark.parametrize("mode", M.MODES)
def test_life_uses_stream_and_keeps_an_auditable_mask_sequence(tmp_path, mode, monkeypatch):
    calls = []
    observe = M.Stream.observe

    def record(self, frame):
        calls.append(frame.shape)
        observe(self, frame)

    monkeypatch.setattr(M.Stream, "observe", record)
    m = M.life(str(DEV / "configs/W1_discs.json"), 1, tmp_path, memory=mode, steps=75,
               save_every=75, log_every=25, device="cpu", env_set={"renew": 500}, **SMALL)
    assert calls == [(1, 64, 64)] * 74
    assert json.loads((tmp_path / "info.json").read_text())["config"]["model"] == m.cfg
    gaps = np.array([0, 0, 0, 0, 8, 16, 24, 32], np.uint8)[np.random.default_rng([1, 182]).integers(8, size=(4, 2))]
    assert (tmp_path / "mask.sha256").read_text().strip() == hashlib.sha256(gaps.tobytes()).hexdigest()
    loaded = M.load(tmp_path / "ckpt_final.pt")
    torch.testing.assert_close(m.state_dict(), loaded.state_dict(), rtol=0, atol=0)
