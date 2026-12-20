"""Causal routing, layout and intervention contracts for vm-00211."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import correction_eval as A
import correction_model as M
import correction_retention as R


def test_exact_start_and_tile_layout():
    bank = M.build(1)
    history = torch.randn(2, 6, 64, 4, 4)
    draft = torch.randn_like(history[:, :2])
    y, schedule, _, counts = bank(history, draft)
    assert torch.equal(y, draft)
    assert counts.sum() == 64
    ids, gains = schedule
    assert (ids[..., 0] != ids[..., 1]).all()
    torch.testing.assert_close(gains.sum(-1), torch.ones(2, 16))
    with torch.no_grad():
        bank.down.normal_(0., .03)
        y = bank(history, draft, schedule)[0]
        for j in range(16):
            row, col = divmod(j, 4)
            x = torch.cat((history[1, -1, :, row, col], draft[1, :, :, row, col].flatten()))
            expect = draft[1, :, :, row, col].flatten().clone()
            for k in range(2):
                i = ids[1, j, k]
                h = F.gelu(bank.up[i] @ x + bank.bias[i])
                expect += gains[1, j, k]*(bank.down[i] @ h)
            torch.testing.assert_close(y[1, :, :, row, col].flatten(), expect, atol=1e-6, rtol=1e-5)


def test_only_selected_experts_receive_prediction_gradients():
    bank = M.build(2)
    with torch.no_grad():
        bank.gate.weight.zero_()
        bank.gate.bias.copy_(torch.arange(20))
        bank.down.normal_()
    history = torch.randn(1, 6, 64, 4, 4)
    output, _, _, _ = bank(history, history[:, :2])
    output.square().mean().backward()
    for p in bank.parameters():
        assert p.grad[:18].count_nonzero() == 0
        assert all(p.grad[i].abs().max() > 0 for i in (18, 19))


def test_corrected_feedback_and_off_equivalence():
    base = M.T.build("Dense", 1).eval().requires_grad_(False)
    original = {k: v.clone() for k, v in base.state_dict().items()}
    bank = M.build(1)
    batch = torch.randint(256, (2, 32, 64, 64), dtype=torch.uint8)
    obs = batch[:, :24]
    no_change, _ = A.predict(base, bank, obs)
    assert torch.equal(no_change, A.E.rollout(base, obs)[0])
    opt = torch.optim.AdamW(bank.parameters(), lr=.0003, weight_decay=0.)
    M.update(base, bank, opt, batch)
    M.check_base(base, original)
    assert bank.down.count_nonzero()
    with torch.no_grad():
        bank.down.normal_(0., .1)
        history = base.codes(obs)
        step1 = bank(history, base.block_codes(history))[0]
        feedback = torch.cat((history[:, 2:], step1), 1)
        step2 = bank(feedback, base.block_codes(feedback))[0]
        expect = (base.paint(step2)*255).round().clamp(0, 255).byte()
    actual, schedule = A.predict(base, bank, obs)
    assert torch.equal(actual[:, 8:16], expect)
    assert torch.equal(actual, A.predict(base, bank, obs, schedule)[0])
    with pytest.raises(ValueError):
        A.predict(base, bank, batch)


def test_cycles_reject_dropped_pairs():
    ids = torch.arange(16).expand(3, 4, 16)
    ids = torch.stack((ids, ids+1), -1)
    source = A.S.sources(np.ones((3, 4, 16), bool), A.S.priorities(1001, 3, 3)[:, :, :4])
    assert np.all(source != np.arange(16))
    actual = A.permute(ids, source).numpy()
    np.testing.assert_array_equal(actual[..., 0], source)
    source[0, 0, 0, 0] = source[0, 0, 0, 1]
    with pytest.raises(ValueError):
        A.permute(ids, source)


def test_replay_after_switch():
    starts = M.T.replay(1)
    result = R.exposure(starts)
    late = starts[40*469:]
    assert result["old"] == (late < 20000).sum()
    assert result["total"] == 80*469*8
    assert result["replay"] == 80*469*7
    assert result["with_old"] == (late.min(1) < 20000).sum()
