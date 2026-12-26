"""Tasks 00471–00472. Exercise alignment, input hashes, exact matching and paired counts."""
import hashlib
from io import BytesIO

import numpy as np
import pytest

import wanscale
import wanscale_scores as score
import wanscale_verify as audit


@pytest.mark.parametrize("scale", [2, 4])
def test_ties_to_even_and_near_ties(scale):
    cells = np.zeros((64, 64, scale, scale), np.uint8)
    cells[0, :4] = np.array([0, 1, 253, 254])[:, None, None]
    cells[0, :4, :scale//2] += 1
    cells[1] = cells[0]
    cells[1, 1, 0, 0] -= 1
    cells[1, 3, -1, -1] += 1
    cells[-1, -1] = 255
    native = cells.swapaxes(1, 2).reshape(64*scale, 64*scale)
    result = audit.pool(native, scale)
    assert result[0, :4].tolist() == [0, 2, 254, 254]
    assert result[1, :4].tolist() == [0, 1, 254, 255]
    assert result[-1, -1] == 255
    np.testing.assert_array_equal(result, score.pool(native, scale), strict=True)


def test_threefold_footprints_round_after_the_whole_block():
    blocks = np.zeros((64, 64, 9), np.uint8)
    blocks[0, 0, :4] = 1
    blocks[0, 1, :5] = 1
    blocks[0, 2, :] = 254
    blocks[0, 2, :4] = 255
    blocks[0, 3, :] = 255
    blocks[-1, 0, -1] = 255
    native = blocks.reshape(64, 64, 3, 3).swapaxes(1, 2).reshape(192, 192)
    reduced = audit.pool(native, 3)
    assert reduced[0, :4].tolist() == [0, 1, 254, 255]
    assert reduced[-1, 0] == 28
    actual = np.random.default_rng(472).integers(256, size=(2, 3, 192, 192), dtype=np.uint8)
    mean = actual.reshape(2, 3, 64, 3, 64, 3).mean(axis=(3, 5))
    np.testing.assert_array_equal(audit.pool(actual, 3), np.rint(mean).astype(np.uint8), strict=True)


def test_prior_arrays_include_reused_pooled_values_and_truth():
    def archive(**arrays):
        data = BytesIO()
        np.savez(data, **arrays)
        data.seek(0)
        return np.load(data, allow_pickle=False)

    shared = {"truth": np.array([3]), "128_pooled": np.array([123], np.uint8)}
    with archive(**shared) as old:
        current = dict(shared, **{"192_pooled": np.array([18], np.uint8)})
        with archive(**current) as new:
            audit.reuse(new, old)
        current["128_pooled"] = np.array([124], np.uint8)
        with archive(**current) as new, pytest.raises(ValueError, match="vm456 128_pooled"):
            audit.reuse(new, old)
        del current["truth"]
        with archive(**current) as new, pytest.raises(ValueError, match="vm456 fields"):
            audit.reuse(new, old)


@pytest.mark.parametrize("size", [128, 256])
def test_independent_digest_includes_anchor_and_all_32_moves(size):
    frames = np.random.default_rng(471).integers(256, size=(5, 33, 64, 64), dtype=np.uint8)
    clips = wanscale.enlarge(frames, size)
    native = clips[:, 1:].copy()
    digest, pooled, error = audit.resample(native, frames, size)
    assert digest == hashlib.sha256(clips).hexdigest()
    assert not error.any()
    np.testing.assert_array_equal(pooled, frames[:, 1:], strict=True)
    frames[0, 0, 0, 0] ^= 1
    native[4, 31, -1, -1] ^= 1
    changed, _, error = audit.resample(native, frames, size)
    assert digest != changed
    assert error[4, 31] == error.sum() == 1
    with pytest.raises(ValueError, match="native reconstruction"):
        audit.resample(clips, frames, size)
    with pytest.raises(ValueError, match="Invalid native"):
        audit.pool(native[:, :1].astype(float), size//64)


def test_all_fields_on_inexact_roundtrip_and_one_damaged_command():
    rng = np.random.default_rng(456)
    states = np.array([[0, 1, 2], [14, 14, 25], [35, 0, 1]]*12, np.int16)
    actions = np.full((3, 12), 2, np.int8)
    actions[1, -8] = 4
    actions[2, -9] = 4
    clean = audit.game.feedback(states, actions.ravel(), audit.game.lights(36, 471)).reshape(3, 12, 64, 64)
    native = clean.repeat(2, -1).repeat(2, -2)
    native[0, -1, 8:24, :] = 48
    native[1] = rng.integers(256, size=native[1].shape, dtype=np.uint8)
    images = {64: clean, 128: native}
    arrays, expected = score.score(clean, actions, images)
    truth = audit.prior.read(clean, False)[0]
    use = audit.groups(actions, (truth == 3).any(-1))
    assert use["refresh"].sum() == 8
    assert use["overlap"].sum() == 9
    masks = []
    for side, pixels in images.items():
        films = np.concatenate([clean[:, :1], clean], axis=1)
        _, restored, error = audit.resample(pixels, films, side)
        fields = audit.prior.results(restored, truth, actions, False)
        for key, value in dict(pooled=restored, **fields).items():
            audit.exact(arrays[f"{side}_{key}"], value, key)
        masks.append({k: v for k, v in fields.items() if v.dtype == bool})
        delta = np.abs(restored.astype(np.int16)-clean).sum((-1, -2))
        assert audit.counts(masks[-1], actions, use, delta, error, side) == expected[str(side)]
    comparison = audit.paired(*masks, use)
    assert comparison == expected["paired"]["64_128"]
    assert comparison["tail"]["all_joint"] == dict(both=1, lost=2, gained=0, neither=0)


@pytest.mark.parametrize("lost,passes", [(1, True), (2, False)])
def test_clip_target_for_180_cases(lost, passes):
    actions = np.zeros((180, 32), np.int8)
    command = np.ones_like(actions, bool)
    board = command.copy()
    board[:lost, -1] = False
    board[:, -9] = False
    masks = dict(joint=board, board=board, command=command)
    use = audit.groups(actions, np.zeros_like(command))
    zero = np.zeros_like(actions)
    row = audit.counts(masks, actions, use, zero, zero, 256)
    assert row["all"]["all_joint"] == 0
    assert row["tail"]["all_joint"] == 180-lost
    assert row["latent_values"] == 147456
    assert row["meets_target"] is passes
