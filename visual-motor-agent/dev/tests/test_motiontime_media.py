"""Check example identity and order independently of model quality."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import motiontime_media as media


def test_balanced_open_examples():
    rows = media.ROWS
    assert rows[0] == 0 and rows[-1] == 1023 and np.all(np.diff(rows) > 0)
    np.testing.assert_array_equal(rows//256, np.arange(4).repeat(8))


def test_subset_keeps_history_and_all_eight_horizons(tmp_path):
    path = tmp_path/"forecast.npy"
    x = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(1024, 8, 64, 64))
    x[:, :, 0, 0] = np.arange(1024)[:, None] % 256
    x[:, :, 0, 1] = np.arange(1024)[:, None] // 256
    x[:, :, 0, 2] = np.arange(1, 9)
    del x
    selected = media.subset(path)
    assert selected.shape == (32, 8, 64, 64)
    for j, index in enumerate(media.ROWS):
        assert np.all(selected[j, :, 0, 0] == index % 256)
        assert np.all(selected[j, :, 0, 1] == index // 256)
        np.testing.assert_array_equal(selected[j, :, 0, 2], np.arange(1, 9))
    np.save(path, selected)
    with pytest.raises(ValueError, match="eight-frame"):
        media.subset(path)
