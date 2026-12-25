"""Task 00451. CPU checks for start selection, command and tile readout, and replay."""
import numpy as np
import pytest

import cursorblock_world as world
import cursorhorizon_verify as audit
import square_world


def test_clear_starts_use_earliest_occurrence_at_target_boundaries():
    rows = np.array([[1, 3, 3, 1], [2, 3, 3, 0], [3, 3, 2, 0], [3, 2, 2, 0],
                     [2, 3, 3, 1], [1, 3, 3, 1]], np.uint8)
    blocks = np.array([[5, 5], [5, 5], [5, 8], [8, 8], [7, 7], [9, 9]], np.uint8)
    assert audit.clear_starts(rows, blocks).tolist() == [[1, 3, 5], [3, 2, 8], [2, 3, 7]]


def test_future_frames_only_exactly_one_command_or_tie():
    frames = np.zeros((1, 2, 8, 64, 64), np.uint8)
    frames[0, 0, :3, 4:12, 8:16] = 75
    frames[0, 0, 3, 4:12, 18:26] = 226
    frames[0, :, 4:, 4:12, 8:16] = 255
    actions, patches = audit.commands(frames)
    assert actions.tolist() == [[b"D", b"?"]]
    assert patches.shape == (1, 4, 5, 8, 8)


def test_cell_decoder_cursor_over_goal_and_ambiguous_cells():
    examples = [world.draw(0, 35, 7), world.draw(11, 11, 0), square_world.draw(12, 34),
                np.maximum(world.draw(3, 1, 8), world.draw(4, 1, 7))]
    frames = np.repeat(np.stack(examples)[:, None], 4, axis=1)
    np.testing.assert_array_equal(audit.tiles(frames), [[0, 35, 7], [11, 11, 0],
                                                         [12, 34, -1], [-2, 1, -2]])


def test_tied_templates_prefer_background_in_four_frame_mean():
    frame = square_world.draw(0, 35)
    raw = np.repeat(frame[None, None], 4, axis=1)
    raw[:, 2:, 17:24, 9:16] = 37
    assert audit.tiles(raw).tolist() == [[-1, 35, -1]]


def test_per_cell_codec_templates_keep_fractional_values_and_check_range():
    book = square_world.boards()[:, :, 17:24, 9:16]
    raw = np.stack([book[1, 1], book[0, 1], book[1, 0], book[0, 0], np.full((7, 7), 122)])
    bank = np.repeat(raw[None], 36, axis=0).astype(np.float32)
    frames = np.repeat(world.draw(14, 35, 6)[None, None], 4, axis=1)
    assert audit.tiles(frames, bank).tolist() == [[14, 35, 6]]
    bank[14, 4] = bank[14, 1]+.1
    bank[14, 1] += .2
    assert audit.tiles(frames, bank).tolist() == [[-1, 35, -2]]
    with pytest.raises(ValueError, match="templates"):
        audit.tiles(frames, bank.astype(np.float64))
    bank[0, 0] = np.nan
    with pytest.raises(ValueError, match="range"):
        audit.tiles(frames, bank)


def test_simulate_collision_misclick_unreadable_and_end():
    starts = np.array([[0, 1, -1], [0, 2, 1]], np.int16)
    actions = np.array([list("CRCL"), list("R?DC")], "S1")
    expected = np.array([[[0, 1, -1], [1, 1, -1], [1, 1, -1], [1, 1, -1]],
                         [[0, 2, 1], [0, 2, 1], [6, 2, 1], [6, 2, 1]]], np.int16)
    result = audit.simulator(starts, actions, expected)
    np.testing.assert_array_equal(result["actual"][:, 1:], expected)
    assert result["hit"].tolist() == [3, 0]
    assert result["valid"].tolist() == [[1, 1, 0, 0], [1, 1, 1, 1]]
    assert result["correct"].tolist() == [[1, 1, 0, 0], [1, 0, 1, 1]]
    assert result["prefix"].tolist() == [[1, 1, 0, 0], [1, 0, 0, 0]]
