"""Task 00229. Dispatch, independent optimizer clocks and the frozen codec boundary."""
import copy

import pytest
import torch
from torch import nn

import latent_wm as L
import twenty_model as T


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def ahead_block(self, history):
        return self.proj(history[:, -2:])


def test_inactive_with_momentum_and_rank_swap():
    torch.manual_seed(7)
    base = Small()
    bank = T.Bank(base, 20, 2)
    refs = [copy.deepcopy(base) for _ in range(20)]
    opts = [torch.optim.AdamW(m.parameters(), lr=3e-5, weight_decay=0.) for m in refs]
    hits = torch.zeros(20)
    gains = torch.tensor([.74, .26])
    for pair in [(0, 9), (3, 9), (9, 0), (6, 4)]:
        ids = torch.tensor(pair)
        history = torch.randn(1, 6, 4)
        old = bank.rows.clone()
        actual = bank.forward(history, ids, gains)
        wanted = history[:, -1:] + sum(g*refs[j].ahead_block(history) for g, j in zip(gains, pair))
        torch.testing.assert_close(actual, wanted)
        for j in pair:
            opts[j].zero_grad()
        actual.square().sum().backward()
        wanted.square().sum().backward()
        bank.advance(ids)
        hits[ids] += 1
        assert torch.equal(bank.steps, hits)
        for j in range(20):
            if j in pair:
                opts[j].step()
            else:
                assert torch.equal(old[j], bank.rows[j])
            torch.testing.assert_close(bank.rows[j, 0], T.flat(refs[j].parameters()), atol=1e-7, rtol=0)


def test_gate_observes_relative_spatial_pattern_of_history_only():
    torch.manual_seed(5)
    gate = T.Gate()
    x = torch.randn(3, 6, 64, 4, 4)
    a = gate(x)
    assert a.shape == (3, 20)
    torch.testing.assert_close(a, gate(x + torch.randn(3, 6, 64, 1, 1)))
    assert not torch.equal(a, gate(x.roll(1, -1)))


@pytest.mark.parametrize("arm", T.ARMS)
def test_full_block_and_independent_checkpoint(tmp_path, monkeypatch, arm):
    torch.manual_seed(6)
    model = L.Model(T.C.MODEL).requires_grad_(False).eval()
    with torch.no_grad():
        model.predictor.out.weight.normal_(std=.025)
    monkeypatch.setattr(T.M, "frozen", lambda *_: (copy.deepcopy(model), "dense"))
    n, k = T.ARMS[arm]
    codec, predictor, gate, digest = T.initial(tmp_path, arm, 1, "cpu")
    assert not hasattr(codec, "predictor")
    assert not any(x.requires_grad for x in codec.parameters())
    weights = T.flat(predictor.parameters()).repeat(n, 1)
    history = torch.randn(1, 6, 64, 4, 4)
    torch.save(dict(weights=weights, gate=gate.state_dict() if gate else None, arm=arm, seed=1,
                    tick=20000, base_sha256=digest, updates=18760,
                    steps=torch.tensor([18760]*k + [0]*(n-k))), tmp_path / "20000.pt")
    codec, nets, gate = T.load(tmp_path, tmp_path, arm, 1, 20000, "cpu")
    assert len(nets) == n and (gate is None) == (n == 1)
    for net in nets:
        assert len(net.blocks) == 6
        assert not any(x.requires_grad for x in net.parameters())
    torch.testing.assert_close(history[:, -1:] + nets[0].ahead_block(history), model.block_codes(history))
    if n > 1:
        ref = T.flat(nets[1].parameters()).clone()
        nets[0].when.add_(1)
        assert torch.equal(ref, T.flat(nets[1].parameters()))
    with pytest.raises(ValueError, match="checkpoint"):
        T.load(tmp_path, tmp_path, arm, 2, 20000, "cpu")


def test_different_targets_do_not_choose_different_winners():
    torch.manual_seed(16)
    codec = L.Model(T.C.MODEL).requires_grad_(False).eval()
    forecaster = codec.predictor
    del codec.predictor
    gate = T.Gate()
    batch = torch.randint(256, (1, 32, 64, 64), dtype=torch.uint8)
    a = T.Trainer(codec, forecaster, copy.deepcopy(gate), graph=False)
    b = T.Trainer(codec, forecaster, copy.deepcopy(gate), graph=False)
    left = a.step(batch)
    batch[:, -8:] = 0
    right = b.step(batch)
    assert torch.equal(left[:4], right[:4])
    assert left[-2] != right[-2]
    with pytest.raises(ValueError, match="one 32-frame window"):
        a.step(batch.repeat(2, 1, 1, 1))


def test_frozen_gate_has_identical_start_and_no_adam_or_feedback(monkeypatch, tmp_path):
    torch.manual_seed(42)
    model = L.Model(T.C.MODEL).requires_grad_(False).eval()
    monkeypatch.setattr(T.M, "frozen", lambda *_: (copy.deepcopy(model), "dense"))
    codec, net, fixed, _ = T.initial(tmp_path, "Random", 1, "cpu")
    _, _, learned, _ = T.initial(tmp_path, "Twenty", 1, "cpu")
    batch = torch.randint(256, (1, 32, 64, 64), dtype=torch.uint8)
    assert torch.equal(T.flat(learned.parameters()), T.flat(fixed.parameters()))
    assert not any(p.requires_grad for p in fixed.parameters())
    t = T.Trainer(codec, net, fixed, graph=False)
    a = t.step(batch)
    b = t.step(batch)
    assert a[-1] == b[-1] == 0 and torch.equal(a[:4], b[:4])
    assert t.gopt is None and t.bank.steps.sum() == 4 and (t.share == .05).all()
    assert torch.equal(T.flat(learned.parameters()), T.flat(fixed.parameters()))
    assert all(p.grad is None for p in fixed.parameters())
