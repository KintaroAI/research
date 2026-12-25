"""Task 00454. Probe nesting, leakage guards and independent multi-object readout."""
import numpy as np
import pytest

import manyblocks_verify as audit


def test_nesting_and_presence_of_zero_obstacles():
    held = audit.cursor_check.trials()[0][:180, :2]
    starts, counts = audit.layouts(held)
    assert starts.shape == (1584, 12)
    assert (starts[:792] == starts[792:]).all()
    groups = starts[:792].reshape(11, 72, 12)
    assert np.array_equal(np.bincount(counts), np.full(11, 144))
    assert (groups[0, :, 2:] == -1).all()
    for n in range(11):
        assert (groups[n, :, :2+n] == groups[-1, :, :2+n]).all()
        assert (groups[n, :, 2+n:] == -1).all()
    assert (groups[1, 60:, 2] == (groups[1, 60:, 1] ^ 1)).all()
    for c, g, *obstacles in groups[-1]:
        assert len(set(obstacles)-{c, g}) == 10


def test_held_pairs_and_duplicate_obstacles_rejected_even_when_reordered():
    starts = np.full((1, 48, 12), -1, np.int16)
    counts = np.full((1, 48), 2, np.uint8)
    held = np.array([[2, 1]])
    starts[:, :, :4] = [0, 1, 4, 5]
    starts[:, np.arange(48) % 24 >= 20, 0] = 1
    audit.check_layouts(starts, counts, held)
    for example, message in [([2, 1, 5, 4], "held pair"), ([3, 3, 4, 5], "held pair"),
                             ([0, 1, 5, 5], "Duplicate"), ([0, 1, 0, 4], "Occupied"),
                             ([0, 1, 5, -1], "padding")]:
        bad = starts.copy()
        bad[0, 0, :4] = example
        with pytest.raises(ValueError, match=message):
            audit.check_layouts(bad, counts, held)
    counts[0, 0] = 1
    starts[0, 0, 2:4] = [7, -1]
    with pytest.raises(ValueError, match="Reserved"):
        audit.check_layouts(starts, counts, held)


def test_true_blocks_lost_mixed_and_spurious_read_separately():
    starts = np.array([[0, 1, 2, 3], [0, 0, -1, -1]])
    frames = audit.render(starts, np.array([-1, -1]), None)
    frames[0, :, 17:24, 25:32] = frames[0, :, 17:24, 9:16]
    frames[0, 0, 17:24, 33:40] = 37
    frames[1, 3, 17:24, 25:32] = 122
    m = audit.objects(starts, frames)
    assert m["blocks_to_cursor"].tolist() == [1, 0]
    assert m["blocks_mixed"].tolist() == [1, 0]
    assert m["extra_blocks"].tolist() == [0, 1]
    assert m["kept_blocks"].tolist() == [0, 0]
    assert m["kept_block_frames"].tolist() == [3, 0]
    assert m["exact_frames"].tolist() == [0, 3]


def test_tied_tile_invalidates_frame_and_command_tie_does_not_win():
    starts = np.array([[0, 1, 2]])
    frames = audit.render(starts, np.array([0]), audit.patterns(1, 45406))
    image = frames.copy()
    y, x = np.nonzero(frames[0, 0, 17:24, 17:24] == 246)
    image[0, 3, 17+y[:8], 33+x[:8]] = 246
    image[:, :, 4:12, 18:26] = image[:, :, 4:12, 8:16]
    result = audit.readout(image, dict(starts=starts, target=frames, actions=np.array([b"U"])))
    assert result["tied_frames"].item() == 1
    assert result["kept_blocks"].item() == 1 and not result["block_clips"].item()
    assert not result["command_correct"].item() and result["lit_ties"].item() == 1


def test_one_step_replay_tolerates_roundoff_but_detects_pixel_error():
    import torch

    class Fake:
        def codes(self, x):
            return torch.zeros(len(x), 1, 64, 4, 4)

        def paint(self, code):
            return torch.zeros(len(code), 4, 64, 64)

    one = np.broadcast_to(np.uint8(1), audit.SHAPE)
    assert audit.replay(Fake(), one, one) == (1., 1.)
    with pytest.raises(ValueError, match="CPU reconstruction"):
        audit.replay(Fake(), one, np.broadcast_to(np.uint8(2), audit.SHAPE))


def test_noise_check_detects_clean_mutation_and_double_scale():
    target = np.full((3, 4, 64, 64), 37, np.uint8)
    z = np.random.default_rng(987).standard_normal(target.shape)
    levels = np.array([0, 5, 25], np.uint8)
    obs = (target+levels[:, None, None, None]*z).round().clip(0, 255).astype(np.uint8)
    audit.check_noise(obs, target, levels)
    with pytest.raises(ValueError, match="noise scale"):
        audit.check_noise(obs, target, np.array([0, 10, 25]))
    obs[0, 3, 0, 0] = 38
    with pytest.raises(ValueError, match="clean"):
        audit.check_noise(obs, target, levels)


def test_render_preserves_one_common_noise_free_lamp_per_nested_scene():
    starts = np.array([[5, 6, -1, -1], [5, 6, 2, 4]])
    lamps = np.tile(audit.patterns(1, 4), (2, 1, 1, 1))
    clips = audit.render(starts, np.array([3, 3]), lamps)
    np.testing.assert_array_equal(clips[0, :, :16], clips[1, :, :16])
    assert np.count_nonzero(clips[0] != clips[1]) == 2*49*4
    scores = audit.commands(np.array([b"R", b"R"]), clips, clips)
    assert scores["command_correct"].all() and not scores["command_error"].any()
