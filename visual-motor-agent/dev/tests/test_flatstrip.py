"""Task 00456. Independent square averages and order of readout versus feedback."""
import numpy as np
import pytest
import torch

from flatstrip import flatten_squares
from visionloop import loop, Readout


def test_all_squares_independent_and_other_pixels_unchanged():
    images = np.random.default_rng(45602).integers(256, size=(7, 4, 64, 64), dtype=np.uint8)
    expected = images.copy()
    for j in range(5):
        x = 8+10*j
        square = expected[:, :, 4:12, x:x+8]
        square[:] = np.rint(square.mean(axis=(-2, -1), keepdims=True))
    raw = torch.from_numpy(images.copy())
    feed = flatten_squares(raw)
    np.testing.assert_array_equal(feed.numpy(), expected, strict=True)
    np.testing.assert_array_equal(raw.numpy(), images, strict=True)
    assert torch.equal(feed, flatten_squares(feed))


def test_rounding_uses_one_frame_and_ties_to_even():
    raw = torch.zeros(1, 4, 64, 64, dtype=torch.uint8)
    for i, level in enumerate((22, 23, 99, 254)):
        raw[0, i, 4:12, 48:56] = level
        raw[0, i, 4:8, 48:56] += 1
    flat = flatten_squares(raw)
    assert flat[0, :, 4, 48].tolist() == [22, 24, 100, 254]
    assert not flat[:, :, :, :48].any()
    with pytest.raises(ValueError):
        flatten_squares(raw.float())


class Pattern:
    """Emit one new speck on each pass and remember exactly what the encoder saw."""
    def __init__(self):
        self.inputs = []

    def codes(self, images):
        self.inputs.append(images.clone())
        return images.float()/255

    def paint(self, codes):
        codes[:, :, 4, 8] = 1
        return codes


@pytest.mark.parametrize("active", (False, True))
def test_first_pass_unmodified_and_measurement_before_feedback(active):
    initial = torch.zeros(1, 4, 64, 64, dtype=torch.uint8)
    initial[:, :, 4:10, 8:16] = 208
    codec = Pattern()
    reader = Readout(initial, torch.tensor([[1, 3, -1]]), torch.tensor([0]))
    saved, trace = loop(codec, initial, reader, saves=(1, 2, 3), capture=False,
                        feedback=flatten_squares if active else None)
    assert torch.equal(initial, codec.inputs[0])
    assert saved[1][0, 0, 4, 8] == 255 and saved[1][0, 0, 11, 8] == 0
    for n in range(1, 4):
        previous = initial.numpy() if n == 1 else saved[n-1]
        assert trace["change"][n-1, 0] == np.abs(saved[n].astype(int)-previous).sum()
        assert trace["pixel_error"][n-1, 0] == np.abs(saved[n].astype(int)-initial.numpy()).sum()
        assert trace["command_correct"][n-1, 0]
        raw = torch.from_numpy(saved[n])
        if n < 3:
            assert torch.equal(codec.inputs[n], flatten_squares(raw) if active else raw)
    assert saved[2][0, 0, 4, 8] == 255
    assert saved[2][0, 0, 11, 8] == (157 if active else 0)
