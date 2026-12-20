"""Task 00220. The spare has A's connections and independent weights, moments and clock."""
from io import BytesIO

import numpy as np
import pytest
import torch

import spare_model as S


def small(seed):
    torch.manual_seed(seed)
    return S.C.L.Model(dict(S.C.MODEL, code=4, depth=2, d_model=16, layers=2, heads=2))


def setup_pair():
    model = small(1)
    mask = S.F.partition(sum(p.numel() for p in model.parameters()))
    original = S.M.Trainer(model, mask, graph=False)
    fresh = S.Trainer(small(220001), mask, graph=False)
    return original, fresh, mask


def checkpoint(tr):
    data = BytesIO()
    torch.save(tr.training("test"), data)
    data.seek(0)
    return torch.load(data, weights_only=True)


def signatures(tr):
    return [tr.signature(i) for i in range(len(tr.halves))]


def test_pair_import_and_full_reload(tmp_path):
    original, tr, mask = setup_pair()
    batch = torch.randint(256, tr.batch.shape, dtype=torch.uint8)
    probe = batch[:1, :24]
    for routes in ([0]*8, [1, 0]*4):
        original.learn(batch, np.array(routes, np.int8))
    expected = signatures(original)
    forecasts = original.probe(probe)
    spare = tr.signature(2)
    a, b, c = tr.halves
    assert a.weight.data_ptr() != c.weight.data_ptr()
    assert torch.equal(a.index, c.index) and torch.equal(a.weight, c.weight)
    tr.restore_pair(checkpoint(original), "test")
    assert signatures(tr) == [*expected, spare]
    assert not torch.equal(a.weight, c.weight) and not c.opt.state
    assert tr.probe(probe)[:2] == forecasts
    assert tr.active == 2
    for path in (0, 1, 2):
        tr.activate(path)
        assert signatures(tr) == [*expected, spare]
        assert tr.active == path

    # Save once with an idle spare and again with C most recently updated.
    for routes in (None, [2]*8, [0, 2, 1, 2]*2):
        if routes:
            frozen = signatures(tr)
            tr.learn(batch, np.array(routes, np.int8))
            if routes == [2]*8:
                assert frozen[:2] == signatures(tr)[:2]
                assert frozen[2] != tr.signature(2)
        before = signatures(tr)
        probe_before = tr.probe(probe)
        saved = checkpoint(tr)
        assert saved["routed"] and saved["updates"] == sum(h["step"] for h in before)
        assert len(saved["optimizers"]) == 3
        assert bool(saved["optimizers"][2]["state"]) == bool(routes)
        both = torch.cat([saved["state"][k].flatten() for k, _ in tr.model.named_parameters()])
        assert torch.equal(both[mask], tr.halves[0].weight)
        assert torch.equal(both[~mask], tr.halves[1].weight)
        assert torch.equal(saved["spare"], tr.halves[2].weight)
        tr = S.Trainer(small(99), mask, graph=False)
        tr.restore(saved, "test")
        assert tr.active is None and signatures(tr) == before
        assert tr.probe(probe) == probe_before

    for route in S.ROUTES:
        (tmp_path / route).mkdir()
    tr.write(tmp_path, 340000, "test")
    for i, route in enumerate(S.ROUTES):
        view = torch.load(tmp_path / route / "ckpt_00340000.pt", weights_only=True)
        assert view["domain"] == route and view["mask_sha256"] == "test"
        model = small(37)
        model.load_state_dict(view["state"])
        weights = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        active = ~mask if i == 1 else mask
        assert torch.equal(weights[active], tr.halves[i].weight)
        assert not weights[~active].any()
        assert S.F.digest(model.dream(probe, 16)) == probe_before[i]


def test_invalid_mask_state_and_scratch():
    pair, tr, mask = setup_pair()
    for bad in (mask.astype(np.uint8), np.zeros_like(mask), mask.reshape(2, -1), mask[:-2]):
        with pytest.raises(ValueError):
            S.Trainer(small(9), bad, graph=False)
    two, three = checkpoint(pair), checkpoint(tr)
    with pytest.raises(ValueError, match="original pair"):
        tr.restore_pair(three, "test")
    for bad in (two, dict(three, spare=three["spare"][:-1]), dict(three, spare=three["spare"].double()),
                dict(three, optimizers=two["optimizers"])):
        with pytest.raises(ValueError, match="packed spare"):
            tr.restore(bad, "test")
    with pytest.raises(ValueError):
        tr.restore_pair(two, "other")
    with pytest.raises(ValueError):
        tr.restore(dict(three, updates=5), "test")
    tr.activate(2)
    tr.live[tr.halves[0].index[0]] += 1
    for path in (0, 2):
        with pytest.raises(RuntimeError, match="active path"):
            tr.signature(path)


def test_three_dense_references_all_splits_and_reloads(monkeypatch):
    class Tiny(torch.nn.Module):
        cfg = dict(lr=.001)

        def __init__(self):
            super().__init__()
            self.eye = torch.nn.Parameter(torch.rand(3))
            self.predictor = torch.nn.Linear(3, 1, bias=False)

        def painters(self):
            return [self.eye]

        def dream(self, history, length):
            value = (self.eye.sum()*60 + self.predictor.weight.sum()*10).round().clamp(0, 255)
            return value.to(torch.uint8).expand(len(history), length, 64, 64).contiguous()

    def update(model, opts, batch):
        for p in model.parameters():
            p.grad = torch.ones_like(p) * (1 + batch[:, 0, 0, 0].float().mean()/255)
        for opt in opts:
            opt.step()

    monkeypatch.setattr(S.C, "update", update)
    monkeypatch.setattr(S.C.L, "Model", lambda _: Tiny())
    S.parity("cpu")
