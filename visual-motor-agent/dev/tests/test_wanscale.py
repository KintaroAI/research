"""Exact pixel replication also covers the context and the dim anchor."""
import numpy as np
import pytest
import torch

import wanboard
from wanscale import ALL_BATCH, COUNT, batches, enlarge


@pytest.mark.parametrize('size', ALL_BATCH)
def test_scale_every_source_byte(size):
    source = np.random.default_rng(471).integers(256, size=(2, 33, 64, 64), dtype=np.uint8)
    before = source.copy()
    scale = size//64
    movie = enlarge(source, size)
    assert movie.shape == (2, 33, size, size)
    for y in range(scale):
        for x in range(scale):
            np.testing.assert_array_equal(movie[..., y::scale, x::scale], before, strict=True)
    np.testing.assert_array_equal(source, before, strict=True)


@pytest.mark.parametrize('size', ALL_BATCH)
def test_video_conversion_retains_all_frames_and_drops_only_anchor(size):
    source = np.random.default_rng(472).integers(256, size=(1, 33, 64, 64), dtype=np.uint8)
    movie = torch.from_numpy(enlarge(source, size))
    video = wanboard.video(movie[:, 0], movie[:, 1:])
    assert video.shape == (1, 3, 33, size, size)
    assert torch.equal(wanboard.grayscale(video), movie[:, 1:])
    assert torch.equal(((video[:, 0, 0]+1)*127.5).round().byte(), movie[:, 0])


@pytest.mark.parametrize('size', ALL_BATCH)
def test_replay_respects_original_batch_boundaries(size):
    all_slices = batches(size, False)
    assert [i for s in all_slices for i in range(s.start, s.stop)] == list(range(COUNT))
    assert all(s.stop-s.start == ALL_BATCH[size] for s in all_slices)
    assert batches(size, True) == [all_slices[0], all_slices[-1]]
