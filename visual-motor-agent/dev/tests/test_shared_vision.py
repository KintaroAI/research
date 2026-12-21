import hashlib

import pytest
import torch

import shared_vision as V


def test_wrong_visual_weights_rejected(tmp_path):
    (tmp_path / "vision_80000.pt").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="80k visual checkpoint"):
        V.load(folder=tmp_path)


def test_frozen_shared_model_preserves_generator(tmp_path, monkeypatch):
    model = V.duration_train.P.vision("cpu")
    path = tmp_path / "vision_80000.pt"
    torch.save(dict(**V.duration_train.metadata(model), tick=80000, state=model.state_dict()), path)
    monkeypatch.setattr(V, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    before = torch.random.get_rng_state()
    codec = V.load(folder=tmp_path)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert not codec.training and all(not p.requires_grad for p in codec.parameters())
    codes = codec.codes(torch.zeros(1, 4, 64, 64, dtype=torch.uint8))
    assert codes.shape == (1, 1, 64, 4, 4)
    assert codec.paint(codes).shape == (1, 4, 64, 64)
