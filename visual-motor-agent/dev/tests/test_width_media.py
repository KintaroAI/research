"""Task 00236. Check input selection, magnified pixels and edge score labels."""
from types import SimpleNamespace

import numpy as np
from PIL import ImageColor
import pytest

import width_media as M


def test_square_clips_match_first_six_origins_and_evaluation_phase(monkeypatch):
    of = np.arange(7)*4
    ep = np.arange(7)[::-1]
    frames = np.broadcast_to(np.arange(7*64, dtype=np.int32).reshape(7, 64, 1, 1), (7, 64, 64, 64))

    def exam(seed, assignment):
        assert (seed, assignment) == (1001, 3)
        return SimpleNamespace(frames=frames, regular=lambda: (ep, of))

    monkeypatch.setattr(M.squares, "exam", exam)
    raw = M.square_frames().reshape(6, 32, 64, 64)
    for i in range(6):
        np.testing.assert_array_equal(raw[i], frames[ep[i], of[i]+1:of[i]+33])
        np.testing.assert_array_equal(raw[i, 12:16], frames[ep[i], of[i]+13:of[i]+17])


def test_reference_crops_use_new_letter_ball_or_solid_disc():
    text = np.zeros((64, 64), np.uint8)
    for t in range(32):
        assert M.detail("Printed Shakespeare", text, t) == (16*(t % 4), 16*((t//4) % 4))
    text[:2, -2:] = 255
    assert M.detail("Breakout", text, 0) == (48, 0)
    text[:20:2, ::2] = 94
    text[38:48, 24:34] = 94
    x, y = M.detail("Discs", text, 0)
    assert x < 25 < x + 16 and y < 39 < y + 16


def test_per_frame_score_counts_both_sides_and_ignores_flat_regions():
    raw = np.zeros((64, 64), np.uint8)
    flat = np.full_like(raw, 80)
    assert M.score(raw, flat) == "—"
    raw[:, 32:] = 32
    flat[:, 31:33] = (3, 28)
    assert M.score(raw, flat) == "3.54"


@pytest.mark.parametrize("world,n,first,pitch", [("Breakout", 5, 200, 320), (M.SQUARES, 6, 150, 276)])
def test_every_column_shows_full_pixels_and_matching_input_crop(world, n, first, pitch):
    raw = np.zeros((1, 64, 64), np.uint8)
    raw[0, 28:30, 36:38] = 255
    # Give every reconstruction a different brightest location elsewhere.
    clips = [raw]
    for i in range(1, n):
        shifted = raw//(i+1)
        shifted[0, 4, i] = 255
        clips.append(shifted)
    view = next(M.movie(world, clips))
    for j, clip in enumerate(clips):
        left = first+j*pitch-128
        np.testing.assert_array_equal(view[232:488:4, left:left+256:4, 0], clip[0])
        np.testing.assert_array_equal(view[534:790:16, left:left+256:16, 0], clip[0, 21:37, 29:45])
        assert tuple(view[224, left+29*4]) == ImageColor.getrgb(M.GOLD)
