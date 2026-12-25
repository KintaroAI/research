"""Task 00459. Replay each step and check training, matched images and visible feedback."""
import numpy as np
import pytest
import torch

import cursor_check
import manyblocks_verify as audit
import movingboard as game


def replay(plan, training):
    """Check the archived states without calling the generator's movement routine."""
    starts = plan["starts"].reshape(-1, 5, 12)
    actions = plan["actions"].reshape(-1, 4)
    counts = plan["counts"].ravel()
    assert (starts.dtype, actions.dtype, counts.dtype) == (np.int16, np.int8, np.uint8)
    assert ((actions >= 0) & (actions < 5)).all()
    assert ((starts[..., :2] >= 0) & (starts[..., :2] < 36)).all()
    assert ((starts[..., 2:] >= 0).sum(2) == counts[:, None]).all()
    assert (np.diff(starts[:, 1:, 0], axis=1) != 0).any(1).all()
    for states, moves, count in zip(starts.tolist(), actions.tolist(), counts.tolist(), strict=True):
        for c, g, *padded in states:
            blocks = set(padded[:count])
            assert padded[count:] == [-1]*(10-count)
            assert len(blocks) == count and blocks.issubset(range(36))
            assert c not in blocks and g not in blocks
            if training and count == 1:
                assert blocks.isdisjoint([g ^ 1, g+(6 if g//6 % 2 == 0 else -6)])
        for before, after, code in zip(states[:-1], states[1:], moves, strict=True):
            c, g = before[:2]
            if code == 4:
                assert c == g == after[0] and after[1] != g
                assert not count or set(after[2:]) != set(before[2:])
            else:
                assert c != g and after[1:] == before[1:]
                dy, dx = ((-1, 0), (1, 0), (0, -1), (0, 1))[code]
                assert divmod(after[0], 6) == (c//6+dy, c % 6+dx)


@pytest.fixture(scope="module")
def probes():
    return game.samples()


def test_train_schedule_deterministic_and_excludes_every_held_pose():
    plan = game.schedule(40)
    for k, v in game.schedule(40).items():
        np.testing.assert_array_equal(v, plan[k], strict=True)
    assert plan["starts"].shape == (40, 48, 5, 12)
    assert plan["actions"].shape == (40, 48, 4)
    assert plan["sigma"].dtype == np.uint8 and set(plan["sigma"].ravel()) == set(range(26))
    assert plan["lights"].dtype == np.int32 and plan["lights"].max() < 32768
    assert set(plan["counts"].ravel()) == set(range(11))
    held = cursor_check.trials()[0][:180, :2].tolist()+[[i, i] for i in range(0, 36, 3)]
    assert set(map(tuple, held)).isdisjoint(map(tuple, plan["starts"][..., :2].reshape(-1, 2).tolist()))
    replay(plan, True)


def test_first_visible_holdout_nested_obstacles_and_actual_clicks(probes):
    replay(probes, False)
    base = cursor_check.trials()[0][:180, :2]
    old, counts = audit.layouts(base)
    np.testing.assert_array_equal(probes["starts"][:, 1, :2], old[:792, :2])
    np.testing.assert_array_equal(probes["counts"], counts[:792])
    grouped = probes["starts"].reshape(11, 72, 5, 12)
    for count in range(11):
        np.testing.assert_array_equal(grouped[count, ..., :2+count], grouped[10, ..., :2+count])
    actions = probes["actions"].reshape(11, 72, 4)
    assert (actions == actions[:1]).all()
    moves = actions[0]
    assert all(set(col) == set(range(5)) for col in moves.T)
    assert ((moves == moves[:, :1]).all(1) & (moves[:, 0] < 4)).any()
    assert ((moves < 2).any(1) & ((moves >= 2) & (moves < 4)).any(1)).sum() > 36
    assert ((moves == 4).sum(1) == 2).any()


def test_post_action_frames_and_speckles_agree_with_independent_renderer(probes):
    boards = probes["starts"][:, 1:].reshape(-1, 12)
    actions = probes["actions"].ravel()
    masks = np.tile(audit.patterns(72, 45905), (11, 1, 1, 1)).reshape(-1, 1, 8, 8)
    # The existing static renderer repeats each state. Compare one image per actual action.
    expected = audit.render(boards, actions, masks)[:, 0]
    np.testing.assert_array_equal(probes["Speckled_0"].reshape(-1, 64, 64), expected)
    for x in range(8, 49, 10):
        expected[:, 4:12, x:x+8] = 48
    np.testing.assert_array_equal(probes["Off_0"].reshape(-1, 64, 64), expected)


def test_noise_field_matches_across_counts_and_light_conditions(probes):
    z = np.random.default_rng(45906).standard_normal((72, 4, 64, 64), dtype=np.float32)
    for k in range(11):
        part = slice(k*72, (k+1)*72)
        for name in ("Off", "Speckled"):
            expected = np.rint(probes[name+"_0"][part]+z*25).clip(0, 255).astype(np.uint8)
            np.testing.assert_array_equal(probes[name+"_25"][part], expected)
    for sigma in (0, 25):
        np.testing.assert_array_equal(probes[f"Off_{sigma}"][:, :, 16:], probes[f"Speckled_{sigma}"][:, :, 16:])


def test_stream_renders_dark_and_lit_sequences_and_matched_noise():
    plan = game.schedule(3)
    stream = game.Stream(plan, "cpu")
    bank = audit.patterns(32768, 45902)
    rng = torch.Generator().manual_seed(45903)
    check = torch.Generator().manual_seed(45903)
    for i in range(3):
        target = game.render(plan["starts"][i], plan["actions"][i])
        target[24:] = game.render(plan["starts"][i, 24:], plan["actions"][i, 24:],
                                  bank[plan["lights"][i, 24:]])
        noisy, original = stream.batch(i, "Denoise", rng)
        np.testing.assert_array_equal(original.numpy(), target)
        expected = torch.randn(original.shape, generator=check)*torch.from_numpy(plan["sigma"][i])[:, None, None, None]
        torch.testing.assert_close(noisy, (expected+original).round().clamp(0, 255).byte(), rtol=0, atol=0)
        assert (original[:24, :, 4:12, 8:16] == 48).all()
        lights = torch.stack([original[24:, :, 4:12, x:x+8] for x in range(8, 49, 10)], dim=2)
        assert ((lights == 225).sum((2, 3, 4)) == 48).all()
        assert torch.equal(lights.long().sum((-1, -2)).argmax(2), torch.as_tensor(plan["actions"][i, 24:]))


def test_training_rejects_duplicate_obstacle():
    plan = game.schedule(1)
    i = np.flatnonzero(plan["counts"][0] >= 2)[0]
    plan["starts"][0, i, 3, 3] = plan["starts"][0, i, 3, 2]
    with pytest.raises(ValueError, match="obstacle count"):
        game.Stream(plan, "cpu")
