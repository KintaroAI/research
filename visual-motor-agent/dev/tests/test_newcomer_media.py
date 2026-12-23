"""Trial forecasts and real training must be attributed to the correct model."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import newcomer_media as m


def trace():
    ids = np.array([[0, 1, 4], [4, 1, 2], [1, 2, 4]], np.uint8)
    return dict(origin=np.array([40, 56, 72]), ids=ids,
                after=np.array([[4, 1], [1, 2], [2, 4]], np.uint8),
                writes=np.repeat(ids[:, :2], [17, 16, 16], axis=0),
                errors=np.zeros((3, 3)), mean=np.zeros(3))


def test_final_trial_cannot_confer_an_update():
    x = trace()
    assert m.replay(x, 80)[:, 4].tolist() == [0, 16, 16]
    assert m.training_runs(x["writes"]) == [[49, 64]]
    row = m.section(x, 0, 80)
    assert row["offers"][4] == row["entered"][4] == 2
    assert row["steps"][4] == 16 and row["first"][4] == 1
    x["writes"][-1] = [2, 4]
    with pytest.raises(AssertionError):
        m.replay(x, 80)


def test_crossing_and_aligned_sample():
    assert m.crossing(np.array([2000, 2001, 2031, 2032])).tolist() == [False, True, True, False]
    x = np.arange(80, dtype=np.uint8).reshape(80, 1, 1)
    sample = np.arange(24, dtype=np.uint8).reshape(3, 8, 1, 1)
    assert m.pictures(x, 64, sample).ravel().tolist() == [55, 7, 15, 23, 63]
    assert m.pictures(x, 64, None).ravel().tolist() == [55, 63]
