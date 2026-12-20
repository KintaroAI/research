"""Task 00219. Synthetic CPU checks of choice, ownership, reloads and graph inputs."""
from io import BytesIO
import json

import numpy as np
import pytest
import torch

import recruit_model as R


IDS = np.array([0, 1, 2, 0, 1, 2], np.uint8)


class Toy(torch.nn.Module):
    cfg = dict(lr=.001)

    def __init__(self):
        super().__init__()
        self.eye = torch.nn.Parameter(torch.ones(3))
        self.predictor = torch.nn.Linear(3, 1, bias=False)

    def painters(self):
        return [self.eye]

    def dream(self, history, n):
        assert history.shape[1:] == (24, 64, 64)
        value = (0, 100, 200)[self.eye.argmax().item()]
        return torch.full_like(history[:, :n], value)


def toy_step(model, opts, batch):
    # Use every parameter's gradient even though only active coordinates can move.
    for p in model.parameters():
        p.grad = torch.ones_like(p) * (1 + batch.float().mean()/255)
    for opt in opts:
        opt.step()


def test_partition_file_and_corruption(tmp_path):
    with pytest.raises(ValueError):
        R.partition(4)
    R.prepare(tmp_path)
    model = R.C.L.Model(R.C.MODEL)
    ids, sha = R.load_mask(tmp_path, model)
    assert sha == R.MASK_HASH and ids.dtype == np.uint8
    assert np.bincount(ids).tolist() == [1371116]*3
    perm = np.random.default_rng(211).permutation(len(ids))
    np.testing.assert_array_equal(ids[perm], np.repeat([0, 1, 2], len(ids)//3))
    path = tmp_path / "mask.json"
    meta = json.loads(path.read_text())
    meta["names"].reverse()
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="metadata"):
        R.load_mask(tmp_path, model)
    ids[0] = (ids[0]+1) % 3
    ids.tofile(tmp_path / "mask.bin")
    with pytest.raises(ValueError, match="partition"):
        R.load_mask(tmp_path, model)


def test_equal_groups_and_no_joint_route():
    for bad in (IDS.astype(bool), IDS.repeat(2), np.array([0, 0, 1, 1, 1, 2], np.uint8)):
        with pytest.raises(ValueError):
            R.Trainer(Toy(), bad, graph=False)
    tr = R.Trainer(Toy(), IDS, graph=False)
    for choice in (np.full(8, -1, np.int8), np.full(8, 3, np.int8), np.zeros(8, np.int32)):
        with pytest.raises(ValueError):
            tr.learn(tr.batch, choice)


def test_ties_multiple_winners_and_c_only(monkeypatch):
    tr = R.Trainer(Toy(), IDS, graph=False)
    calls = []

    def update(model, opts, batch):
        calls.append((tr.active, batch[:, 0, 0, 0].tolist()))
        toy_step(model, opts, batch)

    monkeypatch.setattr(R.C, "update", update)
    x = torch.arange(8, dtype=torch.uint8)[:, None, None, None].expand(-1, 32, 64, 64).clone()
    values = torch.tensor([0, 50, 100, 150, 200, 255, 0, 200], dtype=torch.uint8)
    x[:, -8:] = values[:, None, None, None]
    for i in range(3):
        tr.activate(i)
        raw, errors = tr.assign(x)
        assert tr.active == 2 and raw.dtype == torch.int8 and errors.dtype == torch.int64
        assert raw.tolist() == [0, 0, 1, 1, 2, 2, 0, 2]
        expected = (values[:, None].long() - torch.tensor([0, 100, 200])).square() * (8*4096)
        assert torch.equal(errors, expected)
    tr.learn(x, raw.numpy())
    assert calls == [(0, [0, 1, 6]), (1, [2, 3]), (2, [4, 5, 7])]
    frozen = [tr.signature(i) for i in (0, 1)]
    tr.learn(x, np.full(8, 2, np.int8))
    assert calls[-1] == (2, list(range(8)))
    assert frozen == [tr.signature(i) for i in (0, 1)]
    assert [h.clock for h in tr.halves] == [1, 1, 2] and tr.count == 4


def test_resume_spare_and_trained_states(monkeypatch, tmp_path):
    monkeypatch.setattr(R.C, "update", toy_step)
    tr = R.Trainer(Toy(), IDS, graph=False)
    batch = torch.ones_like(tr.batch)
    probe = batch[:1, :24]
    spare = tr.signature(2)
    for routes in ([0, 1]*4, [2]*8, [2, 0, 1, 0]*2):
        tr.learn(batch, np.array(routes, np.int8))
        expect = [tr.signature(i) for i in range(3)]
        predictions = tr.probe(probe)
        if 2 not in routes:
            assert spare == expect[2]
            assert not tr.halves[2].opt.state and spare["step"] == 0
        data = BytesIO()
        torch.save(tr.training("test"), data)
        data.seek(0)
        tr = R.Trainer(Toy(), IDS, graph=False)
        tr.restore(torch.load(data, weights_only=True), "test")
        assert expect == [tr.signature(i) for i in range(3)]
        assert tr.probe(probe) == predictions
    for route in R.ROUTES:
        (tmp_path / route).mkdir()
    tr.write(tmp_path, 340000, "test")
    for i, route in enumerate(R.ROUTES):
        state = torch.load(tmp_path / route / "ckpt_00340000.pt", weights_only=True)
        assert state["domain"] == route and state["mask_sha256"] == "test"
        packed = torch.cat([v.flatten() for v in state["state"].values()])
        assert torch.equal(packed[IDS == i], tr.halves[i].weight)
        assert not packed[IDS != i].any()


def test_all_splits_dense_reference_with_toy(monkeypatch):
    monkeypatch.setattr(R.C, "update", toy_step)
    monkeypatch.setattr(R.C.L, "Model", lambda cfg: Toy())
    monkeypatch.setattr(R, "partition", lambda: IDS)
    R.parity("cpu")
