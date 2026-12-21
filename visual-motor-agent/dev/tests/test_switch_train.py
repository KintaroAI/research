import numpy as np
import pytest
import torch

import shift_train as T

from shift_data import episode
from switch_train import Schedule


def test_same_boards_and_unchanged_blocked_schedule():
    blocked = Schedule("R"*96+"L"*96, (0, 48000, 96000), "Reference")
    alternating = Schedule("RL"*96, (0, 95500, 96000), "Alternate")
    for run in blocked, alternating:
        run.check()
    for i in range(192):
        ref = episode(i)
        np.testing.assert_array_equal(blocked.episode(i), ref)
        pages = alternating.episode(i)
        np.testing.assert_array_equal(pages[:7], ref[:7])
        sign = 1 if i % 2 == 0 else -1
        np.testing.assert_array_equal(pages[7:], np.roll(pages[:-7], sign, axis=-1))
    with pytest.raises(ValueError):
        alternating.episode(192)


@pytest.mark.parametrize("directions,saves", [
    ("RR", (0, 500, 1000)), ("RL", (0, 500, 500)), ("LR", (0, 499, 1000)),
    ("XX", (0, 500, 1000)), ("RLL", (0, 500, 1000)), ("LR", (0, 1000, 500))])
def test_reject_invalid_schedule(directions, saves):
    with pytest.raises(ValueError):
        Schedule(directions, saves, "Test").check()


def test_live_streams_use_the_original_episodes():
    plan = Schedule("RLRL", (0, 1000, 2000), "Two streams", True)
    plan.check()
    sequential = Schedule("RLRL", (0, 1000, 2000), "One stream")
    for i in range(4):
        np.testing.assert_array_equal(plan.episode(i), sequential.episode(i))
    for dirs, times in (("RRLL", (0, 1000, 2000)), ("RLRL", (0, 500, 2000)), ("RLR", (0, 1000, 1500))):
        with pytest.raises(ValueError):
            Schedule(dirs, times, "Invalid", True).check()


def test_slow_accumulation_and_fast_retention():
    assert T.MEMORY == {"slow": 3000, "decay": 1000}
    live = torch.tensor([2., -0.125, 0., 1.], dtype=torch.float32)
    # Include a difference below one float32 ULP to check slow precision.
    slow = torch.tensor([0., -0.125+1e-9, 1., -1.], dtype=torch.float64)
    candidate, initial = live.clone(), slow.clone()
    for i in range(1, 3001):
        live.copy_(candidate)
        T.consolidate(live, slow)
        if i in (1, 1000, 3000):
            # With a constant candidate the slow trajectory has a closed form.
            expected = candidate.double()+(initial-candidate.double())*(2**(-1/3000))**i
            torch.testing.assert_close(slow, expected, atol=2e-14, rtol=0)
            combined = expected+(candidate.double()-expected)*2**(-1/1000)
            torch.testing.assert_close(live, combined.float(), atol=0, rtol=0)


def test_memory_uses_updated_live_weights_without_resetting_adam():
    class Codec:
        @staticmethod
        def codes(x):
            return x.float().reshape(1, -1, 4, 64, 64).mean(dim=(2, 3, 4))/255

        @staticmethod
        def paint(z):
            return z.repeat_interleave(4, 1)[:, :, None, None].expand(1, 8, 64, 64)

    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([[0.0, -0.1]]))

        def ahead_block(self, z):
            return z[:, -1:]*self.weight

    tr = T.MemoryTrainer(Codec(), Predictor(), graph=False)
    w = Predictor()
    opt = torch.optim.AdamW(w.parameters(), lr=3e-5, weight_decay=0.)
    slow = w.weight.detach().double()
    assert tr.slow.dtype == torch.float64
    torch.testing.assert_close(tr.slow, slow.flatten(), atol=0, rtol=0)
    for i in range(12):
        batch = torch.arange(i, i+32, dtype=torch.uint8)[None, :, None, None].expand(1, 32, 64, 64)
        got = tr.step(batch)
        z = Codec.codes(batch[:, :24])
        pred = z[:, -1:]+w.ahead_block(z)
        code = (pred-Codec.codes(batch[:, 24:])).square().mean()
        pix = (Codec.paint(pred)-batch[:, 24:].float()/255).square().mean()
        torch.testing.assert_close(got[2:4], torch.stack([code, pix]), rtol=0, atol=0)
        (code+pix).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            u = w.weight.double()
            slow = slow*2**(-1/3000)+u*(1-2**(-1/3000))
            w.weight.copy_(slow+(u-slow)*2**(-1/1000))
        torch.testing.assert_close(tr.slow, slow.flatten(), rtol=0, atol=1e-15)
        torch.testing.assert_close(tr.bank.rows[0, 0], w.weight.flatten(), rtol=0, atol=0)
        for slot, key in enumerate(("exp_avg", "exp_avg_sq"), 1):
            torch.testing.assert_close(tr.bank.rows[0, slot], opt.state[w.weight][key].flatten(), rtol=0, atol=0)
        assert tr.count == tr.bank.steps.item() == opt.state[w.weight]["step"].item() == i+1


def test_memory_sidecar_preserves_precision_and_rejects_invalid_state(tmp_path):
    w = torch.tensor([1., 2.])
    T.save_slow(tmp_path, 0, w, w.double())
    s = w.double()+1e-9
    T.save_slow(tmp_path, 500, w, s)
    saved = torch.load(tmp_path/"slow_500.pt", weights_only=True)
    assert saved.device.type == "cpu" and saved.dtype == torch.float64 and saved.ndim == 1
    assert torch.equal(saved, s)
    with pytest.raises(FileExistsError):
        T.save_slow(tmp_path, 500, w, s)
    for live, slow in ((w, s), (w, w), (w, s[:1]), (w, s[None]), (w, s*torch.nan), (w*torch.inf, s)):
        with pytest.raises(ValueError):
            T.save_slow(tmp_path, 0, live, slow)
    assert torch.equal(torch.load(tmp_path/"slow_0.pt", weights_only=True), w.double())
