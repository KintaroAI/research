"""CPU tests of GPU verifier arithmetic, exact comparisons and checkpoint following."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tencontest_verify as V


def test_prefix_loss_and_separate_future_horizons():
    lengths = []

    def residual(past):
        lengths.append(past.shape[1])
        return torch.zeros_like(past[:, :2])

    def render(z):
        frames = z[:, :1].repeat(1, 8, 1, 1)
        frames[:, 7] *= 0.5
        return frames

    model = SimpleNamespace(predictor=SimpleNamespace(ahead_block=residual), paint=render)
    z = torch.zeros((2, 6, 1, 1))
    z[:, 3, 0, 0] = torch.tensor([.5, .25])
    z[:, 5, 0, 0] = torch.tensor([.75, .625])
    batches = [(z, torch.zeros((2, 8, 1, 1)))]
    actual = V.regenerate(model, dict(A=batches, Discs=batches, Breakout=batches))
    assert lengths == [4, 6]*3
    for world in ("A", "Discs", "Breakout"):
        expected = np.array([.25, .0625], np.float32)*(7.25/8)
        np.testing.assert_array_equal(actual[world+"_loss"], expected, strict=True)
        values = [191, 159] if world == "A" else [96, 80]
        np.testing.assert_array_equal(actual[world+"_pixels"].ravel(),
                                      np.array(values, np.uint8), strict=True)


def test_one_ulp_or_one_byte_is_a_failure(tmp_path):
    path = tmp_path/"data.npz"
    data = dict(A_pixels=np.array([0], np.uint8), A_loss=np.array([.1], np.float32))
    np.savez(path, **data)
    V.compare(path, data)
    changes = {"A_pixels": data["A_pixels"]+1, "A_loss": np.nextafter(data["A_loss"], 1.)}
    for key, changed in changes.items():
        with pytest.raises(ValueError, match=key):
            V.compare(path, {**data, key: changed})
    with pytest.raises(ValueError, match="A_loss"):
        V.compare(path, {**data, "A_loss": data["A_loss"].astype(float)})


def test_follow_verifies_each_unique_vector_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(V, "WIDTH", 2)
    monkeypatch.setattr(V, "SAVES", (0, 6000))
    for name in ("forecasts", "weights"):
        (tmp_path/name).mkdir()
    keys, calls = [], []
    for i in range(11):
        x = np.array([0, i], np.float32)
        key = hashlib.sha256(x).hexdigest()
        keys.append(key)
        np.save(tmp_path/"weights"/f"{key}.npy", x)
        np.savez(tmp_path/"forecasts"/f"{key}.npz", A_loss=x)
    for t, names in [(0, keys[:10]), (6000, keys[1:])]:
        (tmp_path/f"state_{t}.json").write_text(json.dumps(dict(weights=names)))
    markers = iter([tmp_path/f"test_{t}.json" for t in (0, 6000)])
    monkeypatch.setattr(V.time, "sleep", lambda _: next(markers).touch())

    def calculate(x):
        calls.append(int(x[1]))
        return dict(A_loss=x)

    with pytest.raises(TimeoutError):
        V.wait_for(tmp_path/"absent", timeout=0)
    with pytest.raises(ValueError, match="Missing"):
        V.check(tmp_path, calculate, False)
    V.check(tmp_path, calculate, True)
    assert calls == list(range(11))
    log = capsys.readouterr().out.splitlines()
    assert len(log) == 2 and "at 0 new 10" in log[0] and "at 6000 new 1" in log[1]
    np.save(tmp_path/"weights"/f"{keys[0]}.npy", np.ones(2, np.float32))
    with pytest.raises(ValueError, match="Invalid parameters"):
        V.check(tmp_path, calculate, False)
