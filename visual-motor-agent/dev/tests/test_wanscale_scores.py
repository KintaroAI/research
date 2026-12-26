"""Task 471. Pixel alignment, native error and matched complete-clip decisions."""
import numpy as np
import pytest

import cursorblock_world as world
import wanscale_scores as scores


def replicate(images, scale):
    return images.repeat(scale, axis=-2).repeat(scale, axis=-1)


@pytest.mark.parametrize("scale", [1, 2, 3, 4])
def test_aligned_footprints_include_boundaries_and_last_partial_batch(scale):
    clean = np.random.default_rng(471).integers(256, size=(5, 4, 64, 64), dtype=np.uint8)
    native = replicate(clean, scale)
    pooled, error = scores.reduce_images(native, clean, 64*scale)
    np.testing.assert_array_equal(pooled, clean, strict=True)
    assert not error.any()
    native[-1, -1, -scale:, -scale:] = 255-clean[-1, -1, -1, -1]
    altered, error = scores.reduce_images(native, clean, 64*scale)
    assert np.count_nonzero(altered != clean) == 1
    assert altered[-1, -1, -1, -1] == 255-clean[-1, -1, -1, -1]
    assert error.sum() == abs(255-2*int(clean[-1, -1, -1, -1]))*scale**2


@pytest.mark.parametrize("scale", [2, 4])
def test_even_rounding_happens_once_for_the_entire_block(scale):
    clean = np.zeros((1, 1, 64, 64), np.uint8)
    native = replicate(clean, scale)
    for j, value in enumerate((0, 1, 2, 253, 254)):
        block = native[0, 0, :scale, j*scale:(j+1)*scale]
        block[:] = value
        block[:, :scale//2] += 1
    # Half the rows contain ones with a single two. Rounding intermediate
    # line means before reducing the other axis can change the final result.
    native[0, 0, -scale:-scale//2, -scale:] = 1
    native[0, 0, -scale:-scale//2, -1] = 2
    pooled, error = scores.reduce_images(native, clean, scale*64)
    np.testing.assert_array_equal(pooled[0, 0, 0, :5], [0, 2, 2, 254, 254])
    assert pooled[0, 0, -1, -1] == 1
    assert error.item() == native.sum()


def test_native_error_does_not_disappear_when_sample_mean_is_exact():
    original = np.full((2, 2, 64, 64), 128, np.uint8)
    native = replicate(original, 4)
    native[..., ::2] = 255
    native[..., 1::2] = 1
    pooled, error = scores.reduce_images(native, original, 256)
    np.testing.assert_array_equal(pooled, original)
    assert (error == 127*256**2).all()
    with pytest.raises(ValueError):
        scores.reduce_images(native, original, 128)
    with pytest.raises(ValueError):
        scores.pool(native.astype(np.float32), 4)


def clips(count=2):
    actions = np.zeros((count, 12), np.int8)
    actions[0, -1] = 4
    frames = np.stack([world.draw(0, 35, 19)]*12)
    frames[-1] = world.draw(35, 35, 19)
    clean = np.repeat(frames[None], count, axis=0)
    for i, x in enumerate(range(8, 49, 10)):
        clean[actions == i, 4:12, x:x+8] = 225
    return clean, actions


def test_same_labels_across_sizes_and_paired_tail_gains_and_losses():
    clean, actions = clips()
    baseline = clean.copy()
    baseline[0, -1, 57:64, 49:56] = 37
    medium = clean.copy()
    medium[1, -2, 4:12, 8:16] = 48
    big = clean.copy()
    big[0, 0, 17:24, 9:16] = 37  # History only
    arrays, table = scores.score(clean, actions,
                                 {256: replicate(big, 4), 64: baseline, 128: replicate(medium, 2)})
    assert set(table["paired"]) == {"64_128", "64_256", "128_256"}
    assert table["paired"]["64_128"]["tail"]["all_joint"] == dict(both=0, gained=1, lost=1, neither=0)
    assert table["paired"]["64_128"]["overlap"]["cursor"]["gained"] == 1
    assert table["paired"]["64_128"]["separate"]["command"]["lost"] == 1
    assert table["256"]["all"]["all_joint"] == 1 and table["256"]["tail"]["all_joint"] == 2
    assert table["128"]["stable"]["all_commands"] == 0
    assert table["128"]["refresh"]["all_commands"] == 1
    assert table["64"]["overlap"]["frames"] == 2
    assert table["64"]["separate"]["frames"] == 14
    assert not table["64"]["meets_target"] and table["256"]["meets_target"]
    for scale in (1, 2, 4):
        key = str(64*scale)
        assert table[key]["latent_values"] == 9216*scale**2
        assert table[key]["latent_shape"] == [16, 9, 8*scale, 8*scale]
        assert arrays[key+"_pooled"].shape == clean.shape
        for group in ("all", "tail", "overlap", "separate", "refresh", "stable"):
            assert table[key][group]["mae"] == table[key][group]["native_mae"]


def test_threshold_counts_whole_sequences_and_needs_179_of_180():
    clean, actions = clips(180)
    trial = clean.copy()
    trial[0, -1, 4:12, 48:56] = 48
    _, scores_one = scores.score(clean, actions, {64: trial})
    assert scores_one["64"]["meets_target"]
    trial[1, -1, 4:12, 8:16] = 48
    _, scores_two = scores.score(clean, actions, {64: trial})
    assert not scores_two["64"]["meets_target"]


def test_ninths_are_rounded_once():
    raw = np.full((1, 1, 192, 192), 254, dtype=np.uint8)
    raw[..., 0, :6] += 1
    raw[..., 1, [0, 3, 4]] += 1
    np.testing.assert_array_equal(scores.pool(raw, 3)[0, 0, 0, :2], [254, 255])


def test_native_average_divides_the_integer_total_once():
    errors = np.zeros((3, 8), dtype=np.int64)
    errors[-1, -1] = 5
    stats = {k: dict(frames=24) for k in ('all', 'tail', 'stable', 'separate')}
    stats.update(refresh=dict(frames=0), overlap=dict(frames=0))
    scores.add_native(stats, errors, 192, np.zeros_like(errors), errors < 0)
    assert stats['tail']['native_mae'] == 5/(24*192*192)
