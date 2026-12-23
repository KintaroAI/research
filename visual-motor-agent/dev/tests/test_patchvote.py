"""Desktop CPU checks of the vm-00393 spatial inference path."""
import hashlib
import json

import numpy as np
import pytest
import torch

import patchvote as p


def test_evidence_axes_and_scale():
    x = torch.zeros(2, 8, 64, 64)
    x[0, 6, 8:16, 48:56] = .5
    x[1, :, 55, 0] = 1.
    full, local = p.evidence(x, torch.zeros_like(x))
    expected = torch.zeros(2, 8, 8)
    expected[0, 1, 6] = .25/8
    expected[1, 6, 0] = 1/64
    assert torch.equal(local, expected)
    assert torch.equal(full, expected.sum((1, 2))/64)


def test_global_and_patch_tie_orderings():
    loss = torch.zeros(2, 10)
    loss[1] = 1
    loss[1, 8], loss[1, 3] = .1, .2
    local = torch.zeros(2, 10, 8, 8)
    maps = p.selection(loss, local)
    assert maps["ids"].tolist() == [[0, 1], [8, 3]]
    for k in ("hard", "coarse"):
        assert (maps[k][0] == 0).all() and (maps[k][1] == 8).all()
    assert (maps["all"] == 0).all()
    assert (maps["soft"] == .5).all()
    assert maps["global_weight"][0] == .5
    assert maps["global_weight"][1].item() == pytest.approx(.100001/.300002)


def test_inverse_adds_epsilon_and_coarse_compares_sums():
    local = torch.ones(1, 10, 8, 8)
    local[:, 7] = .05
    local[:, 2] = .10
    local[0, 2, 2, 6] = 0
    local[0, 7, 2, 6] = .5
    local[0, 7, 4, 4] = 0
    local[0, 2, 4, 4] = 1e-6
    local[0, 0, 7, 3] = .001
    maps = p.selection(local.mean((2, 3)), local)
    assert maps["ids"].tolist() == [[7, 2]]
    assert (maps["hard"] == 2).sum() == 1
    assert (maps["coarse"] == 2).sum() == 1 and maps["coarse"][0, 1, 3] == 2
    assert maps["hard"][0, 7, 3] == 7 and maps["all"][0, 7, 3] == 0
    assert maps["soft"][0, 4, 4].item() == pytest.approx(1/3)
    assert maps["soft"][0, 2, 6] > .999


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -.01, 1.01])
def test_bad_observation_error_rejected(value):
    local = torch.zeros(1, 10, 8, 8)
    loss = torch.zeros(1, 10)
    local[0, 0, 3, 3] = value
    with pytest.raises(ValueError, match="Invalid observed errors"):
        p.selection(loss, local)


class Model:
    """Inexpensive mock decoder which makes code selection observable."""
    def paint(self, z):
        self.received = z.clone()
        return z[:, :, 0].repeat_interleave(4, 1).repeat_interleave(16, 2).repeat_interleave(16, 3)


def test_same_map_on_eight_frames_and_two_latent_grids():
    model = Model()
    x = torch.arange(10, dtype=torch.float32)[None, :, None, None, None]/10
    images = x.expand(1, 10, 8, 64, 64)
    codes = torch.arange(10*2*64*4*4, dtype=torch.float32).reshape(1, 10, 2, 64, 4, 4)
    local = torch.ones(1, 10, 8, 8)
    local[:, 6], local[:, 2] = .1, .3
    local[:, 2, 2:4, 4:6] = .01
    local[:, 9, 2, 5] = 0
    maps = p.selection(local.mean((2, 3)), local)
    result, pair, grids = p.compose(model, images, codes, maps)
    assert tuple(result) == p.METHODS
    assert all(x.shape == (1, 8, 64, 64) for x in result.values())
    assert torch.equal(pair, images[:, [6, 2]])
    assert torch.equal(grids, codes[:, [6, 2]])
    target = codes[:, 6].clone()
    target[:, :, :, 1, 2] = codes[:, 2, :, :, 1, 2]
    assert torch.equal(model.received, target)
    assert torch.equal(result["Latent"], Model().paint(target))
    assert torch.equal(result["Whole"], images[:, 6])
    for k in ("Hard", "Coarse", "All"):
        expected = images[:, 6].clone()
        expected[:, :, 16:32, 32:48] = .2
        if k == "All":
            expected[:, :, 16:24, 40:48] = .9
        assert torch.equal(result[k], expected)
    assert torch.allclose(result["Mean"], torch.full_like(result["Whole"], .4))
    assert result["Soft"][0, 0, 16, 32] < .24
    assert result["Soft"][0, 0, 15, 32] > .49
    assert result["Global"].unique().numel() == 1
    assert .49 < result["Global"].mean() < .5


class TestNet(torch.nn.Module):
    __test__ = False

    def __init__(self):
        super().__init__()
        self.level = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def ahead_block(self, history):
        self.calls.append(history.shape[1])
        return torch.zeros_like(history[:, :2])+self.level


@torch.inference_mode()
def test_predict_keeps_selection_on_prefix_and_rounds_only_final_pixels():
    model = Model()
    model.predictor = TestNet()
    plain = model.paint

    def vary_horizon(z):
        frames = plain(z)
        frames[:, 7] *= .5
        return frames

    model.paint = vary_horizon
    history = torch.zeros(2, 6, 64, 4, 4)
    history[:, 5] = .125
    observed = torch.zeros(2, 8, 64, 64)
    observed[1] = .25
    vectors = [torch.tensor([(i+1)/32]) for i in range(10)]
    a, orig_a = p.predict(model, vectors, history, observed, 6)
    history[:, 5] += .25
    motion, orig_motion = p.predict(model, vectors, history, observed, 7)
    assert model.predictor.calls == [4, 6]*20
    assert a["ids"].dtype == np.uint8 and a["ids"][0].tolist() == [0, 1]
    assert set(a) == set(p.METHODS) | {"ids", "hard", "all", "soft", "coarse", "global_weight",
                                      "pair", "codes", "loss", "local"}
    for k in ("ids", "hard", "all", "soft", "coarse", "global_weight", "loss", "local"):
        np.testing.assert_array_equal(a[k], motion[k], strict=True)
    assert a["pair"][0, 0, 0, 0] == .125+1/32
    assert a["codes"][0, 0, 1, 0, 0, 0] == .125+1/32
    assert a["Whole"][0, 0, 0] == orig_a[0, 0, 0, 0] == 40
    assert motion["Whole"][0, 0, 0] == orig_motion[0, 0, 0, 0] == 52
    assert p.pixels(torch.tensor([.5, 1.5, 2.5])/255).tolist() == [0, 2, 2]


def test_source_checks_manifest_and_component_content(tmp_path, monkeypatch):
    folder = tmp_path/"Cold"
    for kind in ("weights", "forecasts"):
        (folder/kind).mkdir(parents=True)
    keys = [f"{i:064x}" for i in range(10)]
    for key in keys:
        (folder/"weights"/(key+".npy")).write_bytes(b"weights")
        (folder/"forecasts"/(key+".npz")).write_bytes(b"forecast")
    (folder/"state_1.json").write_text(json.dumps(dict(weights=keys)))
    (folder/"test_1.json").write_text(json.dumps(dict(tick=1, Auto={"choice": {}})))
    manifest = tmp_path/"SHA256RESULT"
    manifest.write_text("".join(f"{hashlib.sha256(q.read_bytes()).hexdigest()}  {q.relative_to(tmp_path)}\n"
                                for q in folder.rglob("*") if q.is_file()))
    with pytest.raises(ValueError, match="manifest"):
        p.source(tmp_path)
    monkeypatch.setattr(p, "TICKS", [1])
    monkeypatch.setattr(p, "BANK_SHA", hashlib.sha256(manifest.read_bytes()).hexdigest())
    assert p.source(tmp_path) == {1: (keys, {})}
    (folder/"forecasts"/(keys[-1]+".npz")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        p.source(tmp_path)
