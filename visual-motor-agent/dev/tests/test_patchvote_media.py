"""Open question order, sprite encoding and the two candidate columns."""
from base64 import b64decode
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patchvote_media as media


def test_fixed_samples_are_balanced_across_recordings_and_letter_ages():
    letters = media.selection("A").reshape(4, 7)
    for j, row in enumerate(letters):
        np.testing.assert_array_equal(row % 128, [32*j]*7)
        np.testing.assert_array_equal(row // 128, np.arange(7))
    for world in ("Discs", "Breakout"):
        rows = media.selection(world)
        np.testing.assert_array_equal(rows//256, np.arange(4).repeat(7))
        assert len(np.unique(rows)) == 28 and rows[0] == 0 and rows[-1] == 1023


def test_sprite_roundtrip_and_rejection():
    sample = np.arange(25*64*64, dtype=np.uint8).reshape(25, 64, 64)
    sample[:, 12, 7] = np.arange(25)
    image = Image.open(BytesIO(b64decode(media.sprite(sample))))
    np.testing.assert_array_equal(np.stack(np.split(np.asarray(image), 25, axis=1)), sample)
    with pytest.raises(ValueError):
        media.sprite(sample.astype(np.float32))


def test_saved_decisions_and_images_are_not_reclassified(tmp_path):
    path = tmp_path/"trace.npz"
    archive = {k: np.full((3, 64, 64), i, np.uint8) for i, k in enumerate(media.METHODS)}
    pair = np.zeros((3, 2, 64, 64), np.float32)
    pair[:, 1] = 1
    archive.update(pair=pair, ids=np.array([[4, 2], [7, 1], [6, 8]]),
                   loss=np.zeros((3, 10)), local=np.zeros((3, 10, 8, 8)),
                   hard=np.full((3, 8, 8), 8), all=np.full((3, 8, 8), 1),
                   coarse=np.full((3, 4, 4), 6), soft=np.zeros((3, 8, 8)),
                   global_weight=np.zeros(3))
    np.savez(path, **archive)
    row = media.chosen(path, np.array([2, 1]))[0]
    assert row["ids"].tolist() == [6, 8]
    assert row["images"][:, 4, 32].tolist() == [*range(8), 255]
    assert row["coarse"][2, 1] == 6 and row["hard"][4, 3] == 8
    archive["Whole"][2, 0, 0] = 99
    np.savez(path, **archive)
    with pytest.raises(ValueError, match="winner"):
        media.chosen(path, np.array([2]))
