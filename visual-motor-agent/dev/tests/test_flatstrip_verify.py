"""Task 00456. Check the independent feedback transformation and paired audit."""
import numpy as np
import pytest
import torch

import flatstrip_verify as audit


def test_all_five_squares_round_ties_even_independently_in_each_frame():
    raw = np.full((2, 4, 64, 64), 254, np.uint8)
    expected = raw.copy()
    for i, x in enumerate(range(8, 49, 10)):
        for j, base in enumerate((12, 27, 44, 101)):
            base += i
            raw[:, j, 4:12, x:x+8] = base
            raw[:, j, 4:8, x:x+8] += 1
            expected[:, j, 4:12, x:x+8] = base + base % 2
            raw[1, j, 4, x] -= 1
            expected[1, j, 4:12, x:x+8] = base
    clean = raw.copy()
    out = audit.flattened(raw)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(raw, clean)
    np.testing.assert_array_equal(out, audit.flattened(out))


def test_full_range_rounding_and_preservation_outside_squares():
    raw = np.random.default_rng(12).integers(256, size=(5, 4, 64, 64), dtype=np.uint8)
    raw[0, 0, 4:12, 8:16] = 255
    expected = raw.copy()
    for x in (8, 18, 28, 38, 48):
        patch = expected[:, :, 4:12, x:x+8]
        patch[:] = patch.mean((-2, -1), keepdims=True).round()
    np.testing.assert_array_equal(audit.flattened(raw), expected)


def test_feed_scores_use_own_raw_pixels_and_clean_lit_target():
    codes = np.full(11, b"U")
    raw = np.full((11, 4, 64, 64), 48, np.uint8)
    raw[:, :, 4:10, 8:16] = 225
    data = dict(target=raw, actions=codes, counts=np.arange(11), starts=np.arange(11))
    feed = audit.flattened(raw)
    one = dict(command_correct=1, false_positive=0, lit_below_threshold=0, lit_ties=0,
               command_mae=(44*3+133)/4, square_mean=181., square_std=0., square_change=0.)
    groups = {str(k): dict(feed=one.copy()) for k in range(11)}
    row = dict(feed={**one, "command_correct": 11}, by_count=groups)
    audit.feed_scores(raw, feed, data, codes, row)
    row["by_count"]["5"]["feed"]["square_change"] = 1.
    with pytest.raises(ValueError, match="square_change"):
        audit.feed_scores(raw, feed, data, codes, row)
    feed[0, 3, 40, 31] = 50
    with pytest.raises(ValueError, match="per-frame"):
        audit.feed_scores(raw, feed, data, codes, row)


def test_raw_feedback_transitions_and_cpu_replay_use_different_inputs():
    class Model:
        def codes(self, x):
            assert torch.all(x[:, :, 4:12, 8:16] == 2)
            return torch.zeros(len(x), 1, 64, 4, 4)

        def paint(self, z):
            return torch.zeros(len(z), 4, 64, 64)

    shape = audit.control_audit.SHAPE
    raw = np.zeros(shape, np.uint8)
    previous = raw.copy()
    previous[:, :, 4:8, 8:16] = 3
    feed = audit.flattened(previous)
    t = dict(change=np.full((2, len(raw)), 3*4*32, np.int32), board_change=np.zeros((2, len(raw)), np.int32),
             two_cycle=np.ones((2, len(raw)), bool))
    assert audit.check_step(raw, previous, raw, Model(), feed, t, 2) == (0., 0.)
    with pytest.raises(ValueError, match="change"):
        audit.check_step(raw, feed, raw, Model(), feed, t, 2)


def test_paired_comparison_distinguishes_wins_losses_and_recoveries():
    counts = np.repeat(np.arange(11), 72)
    data = dict(starts=counts, counts=counts)
    old, new = np.zeros((2, 2, 792), bool)
    old[:, 0:10] = True
    new[:, 8:60] = True
    new[0, 8:52] = False
    strict = np.ones_like(new)
    strict[0, 100] = False

    def row(both, wins, losses, size):
        return dict(both=both, win=wins, loss=losses, neither=size-both-wins-losses)

    def group(size, active):
        return dict(endpoint=row(2*active, 50*active, 8*active, size),
                    uninterrupted=row(0, 8*active, 10*active, size))

    rows = dict(**group(792, 1), by_count={str(k): group(72, int(k == 0)) for k in range(11)})
    assert audit.paired(new, old, data, rows, strict) == dict(gain=42, improved=True,
                                                               uninterrupted=False, commands=False)
    rows["by_count"]["0"]["endpoint"]["win"] -= 1
    with pytest.raises(ValueError, match="paired endpoint"):
        audit.paired(new, old, data, rows, strict)
