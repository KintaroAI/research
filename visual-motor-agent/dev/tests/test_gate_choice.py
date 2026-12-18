"""Task 00205. The gate can see only fully observed frames."""
import json

import numpy as np
import pytest
import torch

import gate as G


class Predictor:
    def __init__(self, level):
        self.level = level
        self.contexts = []

    def dream(self, context, horizon):
        assert tuple(context.shape[1:]) == (24, 64, 64)
        assert context.dtype == torch.uint8
        self.contexts.append(context[:, :, 0, 0].numpy().copy())
        return torch.full((len(context), horizon, 64, 64), self.level, dtype=torch.uint8)


def test_history_indices_and_future_blindness():
    frames = np.broadcast_to(np.arange(200, dtype=np.uint8)[None, :, None, None],
                             (1, 200, 64, 64)).copy()
    e, s = np.array([0]), np.array([65])
    x = G.histories(frames, e, s)
    frames[:, 66:] = 255
    np.testing.assert_array_equal(x, G.histories(frames, e, s))
    slow, fast = Predictor(0), Predictor(61)
    out, mask = G.forecast(slow, fast, x)
    for m in (slow, fast):
        np.testing.assert_array_equal(m.contexts[0][0], np.arange(34, 58))
    np.testing.assert_array_equal(fast.contexts[1][0], np.arange(42, 66))
    assert len(slow.contexts) == 1 and mask.item() and np.all(out == 61)
    assert G.recent_error(fast, x)[0] == 4096 * sum((i - 61)**2 for i in range(58, 66))
    for invalid in (30, 200):
        with pytest.raises(ValueError):
            G.histories(frames, e, np.array([invalid]))


def test_ties_extremes_and_batch_order():
    x = np.zeros((65, 32, 64, 64), dtype=np.uint8)
    x[::2, -8:] = 255
    x[1, -4:] = 255
    slow, fast = Predictor(0), Predictor(255)
    a, b = G.recent_error(slow, x), G.recent_error(fast, x)
    assert a[0] == b[3] == 8*4096*255**2
    assert a[1] == b[1]
    y, mask = G.forecast(slow, fast, x, horizon=3)
    expected = np.arange(len(x)) % 2 == 0
    expected[1] = True
    np.testing.assert_array_equal(mask, expected)
    assert (y == (expected.astype(np.uint8) * 255)[:, None, None, None]).all()
    with pytest.raises(ValueError):
        G.choose(a, b[:-1])
    with pytest.raises(ValueError):
        G.choose(-a, b)
    with pytest.raises(ValueError):
        G.recent_error(fast, x[:, :-1])


@pytest.mark.parametrize("ordinary", [False, True])
def test_causal_choice_has_no_access_to_dataset_labels(tmp_path, monkeypatch, ordinary):
    e, s = np.zeros(2, dtype=int), np.array([90, 91])
    history = np.zeros((2, 32, 64, 64), dtype=np.uint8)
    history[1, -8:] = 255
    monkeypatch.setattr(G.E, "EXAMS", {"work": 1001})
    monkeypatch.setattr(G.E, "DOMAINS", ("court",))
    monkeypatch.setattr(G.A, "STEPS", (2000, 5000))
    monkeypatch.setattr(G.A, "marks", lambda path: {"court": {"work": "abc"}})
    monkeypatch.setattr(G, "observations", lambda marks: {("court", "work"): (e, s, history)})
    calls = []
    class Adapter:
        def __init__(self, root, first, arm, seed, step):
            self.model = Predictor(255 if arm in (*G.A.SPLIT, "Ordinary") else 0)
            calls.append((arm, step, self.model))
        def close(self):
            pass
    monkeypatch.setattr(G.A, "adapter", Adapter)
    G.run(tmp_path, None, None, "Court", 2, ordinary=ordinary)
    expected = [("Before", 0), ("Ordinary", 2000), ("Ordinary", 5000)] if ordinary else [
        ("Before",0), ("Decay",2000), ("Decay",5000), ("Slow",2000),
        ("Constant",2000), ("Slow",5000), ("Constant",5000)]
    assert [(arm, n) for arm, n, model in calls if model.contexts] == expected
    files = list(tmp_path.rglob("*.npz"))
    assert len(files) == (2 if ordinary else 4)
    for p in files:
        assert ("_Ordinary_" in p.name) == ordinary
        meta = json.loads(p.with_suffix(".json").read_text())
        assert meta["tie"] == ("ordinary" if ordinary else "combined")
        with np.load(p) as record:
            np.testing.assert_array_equal(record["fast"], [False, True])
            np.testing.assert_array_equal(record["s"], s)
    G.run(tmp_path, None, None, "Court", 2, ordinary=ordinary)
    assert len(calls) == (4 if ordinary else 8)
