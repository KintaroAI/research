"""No checkpoints, models or external inputs are needed for these gallery tests."""
import numpy as np
import pytest

from boardvision_media import N, SIGMAS, atlas, frame, moments, position, selection


def layouts():
    group = np.repeat(np.array([b"empty", b"blocked", b"overlap"]), [180, 360, 72])
    action = np.random.default_rng(45204).permutation(np.resize(np.array(list("UDLRC"), "S1"), N))
    starts = np.zeros((2*N, 3), np.int16)
    return starts, np.tile(group, 2), np.r_[np.full(N, b"?"), action]


def test_named_moves_and_unlit_counterparts():
    inputs = layouts()
    rows = selection(*inputs)
    assert len(rows) == 15
    for kind in ("empty", "blocked", "overlap"):
        assert {r["action"] for r in rows if r["group"] == kind} == set("UDLRC")
    inputs[0][-1, 0] = 1
    with pytest.raises(ValueError, match="Unmatched"):
        selection(*inputs)


def test_video_shows_each_command_and_unlit_boards():
    rows = selection(*layouts())
    clips = {rows[i-len(rows)]["action"] if i >= len(rows) else "?" for i, _, _, _ in moments(len(rows))}
    assert clips == set("UDLRC?")
    assert {s for _, s, _, _ in moments(len(rows))} == set(SIGMAS)


def test_atlas_preserves_spatial_and_temporal_order():
    frames = np.random.default_rng(10).integers(256, size=(2, 4, 64, 64), dtype=np.uint8)
    pixels = atlas(frames)
    for i in range(2):
        for t in range(4):
            np.testing.assert_array_equal(pixels[i*64:i*64+64, t*64:t*64+64], frames[i, t])


def test_identical_input_frame_across_models():
    keys = ["target", "input_25", "Shared_0_25", "Clean_3000_25", "Denoise_3000_25"]
    source = {k: np.arange(8).reshape(2, 4)+10*j for j, k in enumerate(keys)}
    assert frame(source, 1, 25, 2, age=3000) == [6, 16, 26, 36, 46]


def test_crop_covers_paired_objects_and_stays_on_board():
    assert position([20, 15, 21]) == (24, 32)
    assert position([35, 35, 34]) == (44, 48)
