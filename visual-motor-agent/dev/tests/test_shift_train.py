import numpy as np
import torch
import pytest

from shift_data import episode, exam, render, disjoint
from shift_train import Symbols


def test_no_repeated_boards_and_direction():
    disjoint()
    for e, sign in [(0, 1), (95, 1), (96, -1), (191, -1), (192, 1), (203, 1)]:
        ids = episode(e)
        assert ids.shape == (500, 16)
        np.testing.assert_array_equal(ids[7:], np.roll(ids[:-7], sign, axis=-1))
        np.testing.assert_array_equal(ids[112:], ids[:-112])
    with pytest.raises(ValueError):
        episode(204)


def test_age_and_current_page_are_matched():
    right, left = exam("right"), exam("left")
    np.testing.assert_array_equal(right["history"][:, :, -1], left["history"][:, :, -1])
    for data, step in ((right, 1), (left, -1)):
        for age in range(7):
            past, future = data["history"][age], data["future"][age]
            expected = np.roll(past[:, -1], step, axis=-1)
            assert np.all(past[:, -1] != expected)
            assert np.all(past != expected[:, None])
            np.testing.assert_array_equal(future[:, 6-age], expected)
            np.testing.assert_array_equal(future[:, 6], expected)


def test_direct_path_exact_roundtrip():
    model = Symbols("cpu")
    seq = np.stack([episode(0)[:32], episode(1)[:32]])
    encoded = model.codes(torch.from_numpy(seq))
    assert encoded.shape == (2, 8, 64, 4, 4)
    np.testing.assert_array_equal(model.scores(encoded).argmax(-1), seq)
    np.testing.assert_array_equal((model.paint(encoded)*255).round().byte().numpy(), render(seq))
