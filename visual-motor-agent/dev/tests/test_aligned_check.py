"""Task 00327. Distinguish retimed exposures, untouched keys and immutable open histories."""
import numpy as np
import pytest
import torch

import aligned_check as C


def test_ineligible_probe_uses_last_but_key_keeps_first_24(monkeypatch):
    frames = np.stack([np.repeat(np.arange(6), [6, 6, 6, 6, 6, 8]), np.arange(38)])
    frames = frames.astype(np.uint8)[:, :, None, None]
    original = frames[:, :24, 0, 0].astype(float)
    altered = np.repeat([1, 2, 3, 4], [6, 7, 7, 4])
    keys = np.stack([original, np.stack([altered, original[1]])])
    eligible = np.array([True, False])

    class Model:
        def codes(self, x):
            return x[:, :, 0, 0].double()

    def probe(model, shown):
        np.testing.assert_array_equal(shown[1], frames[1, 6:])
        np.testing.assert_array_equal(shown[0, 24:, 0, 0], [4]*3+[5]*5)
        return model.codes(shown[:, :24]), torch.zeros((2, 2)).numpy()

    monkeypatch.setattr(C.S, "lag", lambda z: z)
    monkeypatch.setattr(C.V, "probe", probe)
    args = Model(), frames, keys, C.digests(frames), np.zeros((2, 2), np.float32), eligible
    C.verify(*args)
    keys[1, 1] = np.arange(6, 30)
    with pytest.raises(AssertionError):
        C.verify(*args)
    keys[1] = original
    with pytest.raises(AssertionError):
        C.verify(*args)


def test_mapping_follows_order_and_held_out_keys_remain_ordinary():
    basis = np.eye(3)
    features = np.repeat(basis, 112, axis=0)
    flags = features[:, 1].astype(bool)
    cases = {w: np.repeat(basis[i:i+1], n, axis=0)
             for i, (w, n) in enumerate(zip(C.S.WORLDS, C.S.SIZES))}
    trace, row = C.run_order(features, flags, (0, 1, 2), cases)
    assert row["mapping"] == [2, 0, 1] and row["correct"] == [112]*3 and row["passed"]
    assert row["first_a"] == [2]*3 and row["abandoned"] == 0
    np.testing.assert_array_equal(np.flatnonzero(trace["temporary"]), [56, 168])
    np.testing.assert_array_equal(np.flatnonzero(trace["requests"]), [0, 56, 57, 168, 169])
    # Perfect assignments can still fail by picking the wrong slot on open A.
    cases["A"][:45] = basis[1]
    _, row = C.run_order(features, flags, (2, 0, 1), cases)
    assert row["mapping"] == [0, 1, 2] and row["correct"] == [112]*3
    assert not row["passed"] and row["open"] == [851, 896, 1024]


def test_zero_control_budget_and_both_pass_floors():
    def row(errors):
        return dict(correct=[112-errors, 112, 112], passed=errors <= 1)

    results = [[[row(0), row(0)] for _ in range(6)] for _ in range(29)]
    assert C.decision(results)["advance"]
    results[8][0][1] = row(1)
    assert not C.decision(results)["advance"]
    results[8] = [[row(4), row(2)] for _ in range(6)]
    result = C.decision(results)
    assert result["advance"] and result["passes"]["Aligned"] == [48, 120]
    assert result["errors"] == {"Raw": [0, 24], "Aligned": [0, 12]}
    results[0][0][1]["passed"] = False
    assert not C.decision(results)["advance"]
    results[0][0][1]["passed"] = True
    results[9][0][1]["passed"] = False
    assert not C.decision(results)["advance"]
    with pytest.raises(ValueError):
        C.decision(results[:-1])
