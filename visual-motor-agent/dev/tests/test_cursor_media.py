"""Saved cursor playback, score thresholds and real glyph pixels."""
import base64
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursor_media as media


def test_pixel_votes_and_abstention():
    tiles = np.stack([media.draw(0, 1, ch)[:16, :16] for ch in media.COMMANDS+"?"])
    assert "".join(media.votes(tiles)) == media.COMMANDS+"?"
    assert media.decision("CC?C") == "C"
    assert media.decision("UUDD") == "?"
    assert media.decision("R??R") == "?"


def test_click_moves_target_and_real_transitions_are_checked():
    start = np.array([0, 7, 35])
    row = media.scripted(start)
    assert row["a"] == "RDCRRRRDDDDC"
    assert row["hit"] == [3, 12] and row["b"][3] == [7, 35]
    actions = np.array(list(row["a"]), dtype="S1")
    states = np.asarray(row["b"])
    reads = media.votes(row["pixels"])
    args = (start, actions, states, row["hit"], row["pixels"], reads)
    assert media.trial(*args)["v"] == row["v"]
    states[3, 1] = 7
    with pytest.raises(ValueError, match="transition"):
        media.trial(*args)
    states[3, 1] = 35
    actions[2] = b"?"
    with pytest.raises(ValueError, match="votes"):
        media.trial(*args)


def test_timeout_and_lossless_storage():
    start = np.array([11, 23, 7])
    actions = np.array(list("?"*12), dtype="S1")
    boards = np.tile(start[:2], (13, 1))
    pixels = np.zeros((12, 4, 16, 16), np.uint8)
    pixels[:, :, 0, 0] = np.arange(48).reshape(12, 4)
    row = media.trial(start, actions, boards, [0, 0], pixels, media.votes(pixels))
    packed = media.packed(row)
    assert "full" not in packed and packed["hit"] == [0, 0]
    strip = np.asarray(Image.open(BytesIO(base64.b64decode(packed["pixels"]))))
    assert np.array_equal(strip.reshape(12, 16, 4, 16).transpose(0, 2, 1, 3), pixels)


def test_recovery_includes_check_before_return_and_requires_acquisition():
    scores = {t: dict(held=dict(n=180, hit=90), seen=dict(n=180, hit=144)) for t in media.TICKS}
    scores[100000]["held"]["hit"] = 144
    scores[300000]["held"]["hit"] = 135
    assert media.outcome(scores) == dict(acquired=True, retained=False, recovery=0, drop=5)
    scores[300000]["held"]["hit"] = 134
    scores[300032]["held"]["hit"] = 135
    assert media.outcome(scores)["recovery"] == 32
    scores[0]["held"]["hit"] = 91
    assert media.outcome(scores)["retained"] is None and media.outcome(scores)["recovery"] is None
