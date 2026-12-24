"""Held-out-only first move diagnostics, including imbalanced classes and ties."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import movecheck_media as media


def test_macro_recall_and_native_clicks():
    labels = np.repeat(np.arange(4, dtype=np.uint8), [15, 15, 75, 75])
    actions = labels.copy()
    actions[:15] = 4
    actions[15:30] = 5
    matrix = np.zeros((4, 6), int)
    matrix[0, 4] = matrix[1, 5] = 15
    matrix[2, 2] = matrix[3, 3] = 75
    data = dict(confusion=matrix.tolist(), balanced=50.0, correct=150)
    assert media.check_metric(data, labels, actions) == "C"*15+"?"*15+"L"*75+"R"*75
    with pytest.raises(ValueError, match="disagree"):
        media.check_metric(dict(data, balanced=100*150/180), labels, actions)


def test_grid_maintains_all_four_forecasts_for_every_start():
    squares = np.random.default_rng(123).integers(0, 256, (180, 4, 5, 8, 8), dtype=np.uint8)
    atlas = media.grid(squares)
    for i, patches in enumerate(squares):
        y, x = divmod(i, 12)
        restored = atlas[32*y:32*y+32, 40*x:40*x+40].reshape(4, 8, 5, 8).transpose(0, 2, 1, 3)
        assert np.array_equal(patches, restored)


def test_native_exact_tie_and_held_out_subset(tmp_path):
    squares = np.zeros((408, 4, 5, 8, 8), np.uint8)
    squares[0, 3, 2, 7, 7] = 1
    native = np.full(408, 5, np.uint8)
    native[0] = 2
    native[180:] = 1
    file = tmp_path/"features.npz"
    np.savez_compressed(file, squares=squares, native=native)
    raw, commands = media.native_crops(file)
    assert raw.shape[0] == 180 and commands.tolist() == [2]+[5]*179
    native[0] = 5
    np.savez_compressed(file, squares=squares, native=native)
    with pytest.raises(ValueError, match="pixels"):
        media.native_crops(file)
