"""Task 00179. Verify the ramp, feedback inputs and complete online resumption."""
from pathlib import Path

import numpy as np
import pytest
import torch

import latent_wm as L
import progressive_wm as P

SMALL = dict(config=str(Path(__file__).resolve().parents[1] / "configs/W1_discs.json"),
             seed=2, device="cpu", env_set=dict(renew=9), window=32, block=8, clip=4, tokens=16,
             wide=1, joint=1, code=4, depth=2, d_model=16, layers=1, heads=2, batch=2,
             save_every=12, log_every=12)


def identical(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for name in a:
            identical(a[name], b[name])
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            identical(x, y)
    elif torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    else:
        assert a == b


def test_schedule():
    count = 0
    for tick in range(1, 120002):
        count += P.use_feedback("ramp", tick, 60000)
        j = max(0, tick - 60000)
        assert count == min(j * (j + 1) // 120000, 30000 + max(0, j - 60000))
        assert P.use_feedback("always", tick, 60000)
    with pytest.raises(ValueError):
        P.use_feedback("teacher", 60, 60)


@pytest.mark.parametrize("mode", ["ramp", "always"])
def test_uninterrupted_equals_resumed_including_replay_optimizer_and_world(tmp_path, mode):
    base = dict(SMALL, span=48, curriculum=mode)
    full = tmp_path / "full"
    out = tmp_path / "continued"
    P.life(**base, out=full, steps=96)
    original = L.life(**SMALL, out=tmp_path / "baseline", steps=48, two_blocks=int(mode == "always"))
    checkpoint = full / "state_00000048.pt"
    first = torch.load(checkpoint, weights_only=True)
    torch.testing.assert_close(first["weights"], original.state_dict(), rtol=0, atol=0)
    P.life(**base, out=out, steps=96, resume=checkpoint)
    a, b = [torch.load(p / "state_00000096.pt", weights_only=True) for p in (full, out)]
    identical(a, b)
    draws = a["draws"]
    lengths = np.arange(1, 97) - draws[:, 0].numpy()
    for tick in range(1, 97):
        window = 40 if P.use_feedback(mode, tick, 48) else 32
        if tick < window:
            assert (draws[tick - 1] == -1).all()
        else:
            assert lengths[tick - 1] == window
            assert 0 <= draws[tick - 1, 1] <= tick - window
    assert a["world"]["t"] == 95
    assert (a["world"]["renewals"] > 0).any()
    with pytest.raises(ValueError, match="same seed"):
        P.life(**dict(base, seed=1), out=tmp_path / "wrong", steps=96, resume=checkpoint)
    with pytest.raises(FileExistsError):
        P.life(**base, out=full, steps=96, resume=checkpoint)


def test_inference_has_no_dependency_on_schedule(tmp_path):
    folder = tmp_path / "trained"
    model = P.life(**SMALL, out=folder, span=48, curriculum="ramp", steps=48)
    adapter = P.Latent(folder, 48, device="cpu")
    inputs = torch.randint(256, (2, 24, 64, 64), dtype=torch.uint8)
    expected = model.dream(inputs, 100)
    model.two_blocks = 1
    torch.testing.assert_close(adapter.model.dream(inputs, 100), expected, rtol=0, atol=0)
    torch.testing.assert_close(model.dream(inputs, 100), expected, rtol=0, atol=0)
