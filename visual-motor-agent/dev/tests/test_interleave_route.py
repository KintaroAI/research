"""Task 00348. Ignore padding and handle reordered visits."""
import numpy as np
import pytest

from interleave_route import allocate, opening, schedule, R
import interleave_eval as E


def test_skip_padding_and_resolve_reverse_order(monkeypatch):
    keys = np.repeat([1, 0, 2, 3, 2], 96)
    padded = np.r_[np.full(31, -1), keys]

    def batches(clips, n):
        np.testing.assert_array_equal(clips, keys)
        assert len(keys) == n
        for a in range(0, n, 64):
            yield a, np.eye(4, 4096, dtype=np.float32)[keys[a:a+64]]

    monkeypatch.setattr(R, "batches", batches)
    record = allocate(padded, padded < 2, *opening("Empty", None), [0, 63, len(padded)])
    np.testing.assert_array_equal(record["mapping"][-1], [0, 1, 2, 2])
    np.testing.assert_array_equal(record["counts"][1], [1, 0, 0, 0])
    assert np.all(record["chosen"][:62] == R.REFUSE)
    writes = schedule(record)[31:].reshape(-1, 96)
    assert (writes[:, :31] == 3).all()
    np.testing.assert_array_equal(writes[:, 31:], np.repeat([[0], [1], [2], [2], [2]], 65, axis=1))


def test_reading_outside_schedule(tmp_path):
    with pytest.raises((AssertionError, RuntimeError, ValueError), match="Bad open"):
        E.evaluate(tmp_path, None, None, None, 1, ["Fixed"], [0, 8000])
